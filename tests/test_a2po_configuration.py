import subprocess
import sys

from rhappo.registry import ROOT,plan


def test_official_a2po_paper_arguments_are_fully_resolved():
    for method in ['a2po','r_a2po']:
        args=plan('smac27m_a2po',method,1)['configuration']['official_args']
        assert args['num_env_steps']==10000000
        assert args['n_rollout_threads']==10 and args['episode_length']==320
        assert args['gamma']==.99 and args['clip_param']==.2 and args['others_clip_param']==.1
        assert args['eval_episodes']==32 and args['n_eval_rollout_threads']==1
        assert args['ppo_loop_first'] and args['share_policy'] and args['use_two_stage']


def test_configuration_planning_requires_no_simulator_or_torch_import():
    code="from rhappo.registry import plan; import sys; plan('smac27m_a2po','r_a2po',1); assert 'pysc2' not in sys.modules and 'torch' not in sys.modules"
    subprocess.run([sys.executable,'-c',code],cwd=ROOT,check=True,capture_output=True,text=True)
