"""Common actor/critic training path for Full, Semantic and Random masks.

The arms share their updates and differ in mask selection and audit outputs.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from rhappo.integrations.harl.rhappo_runner import RHAPPOHARunner, _t2n
from rhappo.studies.mainmap.count_mask import masks_for_order, propagation_from_masks, sha
from rhappo.studies.mainmap.snapshot_state import normalizer_snapshot


class CountMaskRunner(RHAPPOHARunner):
    def save(self):
        super().save()
        if self.value_normalizer is not None:
            torch.save(normalizer_snapshot(self.value_normalizer),Path(self.save_dir)/'value_norm_aux.pt')

    def __init__(self, *args, arm, order_path, mask_seed, audit_dir, **kwargs):
        self.arm = arm
        self.order_path = Path(order_path)
        self.orders = json.loads(self.order_path.read_text())['orders']
        self.mask_seed = int(mask_seed)
        self.audit_dir = Path(audit_dir)
        self.audit_dir.mkdir(parents=True,exist_ok=True)
        self.previous_masks = None
        # All three algorithms have identical base actor configuration and seed.
        super().__init__(*args, factor_strategy='predecessor' if arm=='full' else 'ancestor', **kwargs)
        assert len(self.orders)*self.algo_args['train']['episode_length']*self.algo_args['train']['n_rollout_threads'] >= self.algo_args['train']['num_env_steps']

    def train(self):
        actor_train_infos=[]
        advantages=self._compute_advantages()
        increment=self.algo_args['train']['episode_length']*self.algo_args['train']['n_rollout_threads']
        sweep=self._total_env_steps//increment
        current_step=self._total_env_steps+increment
        order=self.orders[sweep]
        masks=masks_for_order(order,self.schedule_spec.ancestors,arm=self.arm,
                              mask_seed=self.mask_seed,sweep=sweep)
        propagation=propagation_from_masks(masks)
        predecessor=self._empty_factor()
        restricted={i:self._empty_factor() for i in range(self.num_agents)}
        latest_rows=[]
        mask_audit=[]
        for position,agent in enumerate(order):
            full_factor=predecessor.copy()
            restricted_factor=restricted[agent]
            self.actor_buffer[agent].update_factor(restricted_factor)
            agent_adv=self._agent_advantage_slice(agent,advantages)
            old=self._evaluate_action_log_probs(agent)
            started=time.perf_counter()
            if self.state_type=='EP':
                info=self.actor[agent].train(self.actor_buffer[agent],advantages.copy(),'EP')
            elif self.state_type=='FP':
                info=self.actor[agent].train(self.actor_buffer[agent],advantages[:,:,agent].copy(),'FP')
            else: raise NotImplementedError(self.state_type)
            seconds=time.perf_counter()-started
            new=self._evaluate_action_log_probs(agent)
            delta=_t2n(getattr(torch,self.action_aggregation)(torch.exp(new-old),dim=-1).reshape(
                self.algo_args['train']['episode_length'],self.algo_args['train']['n_rollout_threads'],1))
            row=self._log_ratio_row(agent,full_factor,restricted_factor,agent_adv,
                                    current_step,position,len(masks[agent]),delta,seconds)
            row['e1_arm']=self.arm
            row['mask_sha256']=sha(masks[agent])
            row['sweep']=sweep
            # F trains with full; its restricted branch is intentionally full,
            # so cond_set_size_train remains exact for all three arms.
            latest_rows.append(row)
            sem=set(self.schedule_spec.ancestors[agent])
            selected=set(masks[agent])
            previous=set(self.previous_masks[agent]) if self.previous_masks else selected
            mask_audit.append(dict(agent=agent,retained=list(masks[agent]),
                                   ancestor_overlap=len(selected&sem),
                                   turnover=len(selected^previous),
                                   variable_mask_possible=position>len(sem)>0))
            predecessor=predecessor*delta
            for target in propagation[agent]: restricted[target]=restricted[target]*delta
            actor_train_infos.append(info)
        critic_info=self.critic.train(self.critic_buffer,self.value_normalizer)
        self._total_env_steps=current_step
        self._latest_ratio_rows=latest_rows
        self._maybe_flush_variance_rows()
        with (self.audit_dir/'mask_stream.jsonl').open('a') as handle:
            handle.write(json.dumps(dict(sweep=sweep,step=current_step,order=order,
                                         masks=mask_audit,mask_sha256=sha(masks)))+'\n')
        self.previous_masks=masks
        # Retain prospectively chosen early/mid/late weights, instead of only
        # overwriting the final checkpoint as the historical runner did.
        for threshold in (1000000,5000000,9500000):
            if self._total_env_steps-increment < threshold <= self._total_env_steps:
                original=self.save_dir
                directory=self.audit_dir/'checkpoints'/f'step_{current_step}'
                directory.mkdir(parents=True,exist_ok=False)
                try:
                    self.save_dir=directory
                    self.save()
                finally:
                    self.save_dir=original
        return actor_train_infos,critic_info
