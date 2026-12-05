'use strict';
const $=id=>document.getElementById(id);
const EVIDENCE=JSON.parse(document.getElementById('rhappo-evidence').textContent);
const LOCALE=JSON.parse(document.getElementById('rhappo-locale').textContent);
const displayName=name=>LOCALE.labels[name]||name;
const PRESETS={
 tree:{name:'平衡树',edges:EVIDENCE.presets.tree.edges,pos:[[50,12],[27,36],[76,36],[14,60],[40,60],[65,60],[89,60],[14,84],[40,84]],note:'9 个智能体；选中节点，查看它实际需要哪些前序比率。'},
 star:{name:'星形结构',edges:Array.from({length:8},(_,i)=>[0,i+1]),pos:[[50,12],[10,48],[36,48],[64,48],[90,48],[10,82],[36,82],[64,82],[90,82]],note:'所有非根节点只依赖根节点。更浅的结构带来更短的祖先乘积。'},
 chain:{name:'链式结构',edges:Array.from({length:8},(_,i)=>[i,i+1]),pos:[[15,12],[50,12],[85,12],[85,48],[50,48],[15,48],[15,84],[50,84],[85,84]],note:'每个前序节点都是当前节点的祖先，没有比率可以移除。'}
};
const state={preset:'tree',order:[0,1,2,3,4,5,6,7,8],step:8,playing:false,timer:null,tab:'method',result:'primary'};
function ancestors(node,edges){const result=new Set();let stack=[node];while(stack.length){const t=stack.pop();for(const[a,b]of edges)if(b===t&&!result.has(a)){result.add(a);stack.push(a)}}return result}
function selection(preset,order,step){const target=order[step];const pred=order.slice(0,step);const anc=ancestors(target,PRESETS[preset].edges);return{target,pred,kept:pred.filter(x=>anc.has(x)),removed:pred.filter(x=>!anc.has(x)),anc}}
function legalOrder(edges,choose=Math.random){const available=[],indegree=Array(9).fill(0),out=Array.from({length:9},()=>[]);for(const[a,b]of edges){indegree[b]++;out[a].push(b)}for(let i=0;i<9;i++)if(!indegree[i])available.push(i);const order=[];while(available.length){const pick=Math.min(available.length-1,Math.floor(choose()*available.length));const n=available.splice(pick,1)[0];order.push(n);for(const child of out[n])if(!--indegree[child])available.push(child)}return order}
function productMarkup(ids,restricted){return'<span class="factor-symbol">F = </span>'+(ids.length?ids.map((id,i)=>(i?'<span class="times">×</span>':'')+'<span class="ratio-chip '+(restricted?'kept':'')+'">ρ<sub>'+id+'</sub></span>').join(''):'<span class="factor-symbol">1</span>')}
function renderGraph(id,restricted,s){const p=PRESETS[state.preset];const graph=$(id);const focusId=document.activeElement?.dataset?.agent;const hadFocus=graph.contains(document.activeElement);const mark=id+'-arrow';let out='<svg viewBox="0 0 400 276" preserveAspectRatio="none" aria-hidden="true"><defs><marker id="'+mark+'" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0 0L6 3L0 6" fill="#9eafbd"/></marker></defs>';
for(const[a,b]of p.edges){const [x1,y1]=p.pos[a].map((v,i)=>v*(i?2.76:4));const[x2,y2]=p.pos[b].map((v,i)=>v*(i?2.76:4));const len=Math.hypot(x2-x1,y2-y1);const dx=(x2-x1)/len,dy=(y2-y1)/len;const on=restricted?(s.anc.has(a)&&(s.anc.has(b)||b===s.target)):(s.pred.includes(a)&&(s.pred.includes(b)||b===s.target));out+='<line class="edge '+(on?'on':'')+'" x1="'+(x1+dx*20)+'" y1="'+(y1+dy*20)+'" x2="'+(x2-dx*23)+'" y2="'+(y2-dy*23)+'" marker-end="url(#'+mark+')"/>'}out+='</svg>';
for(let i=0;i<9;i++){let cls='',meaning='尚未更新';if(i===s.target){cls='target';meaning='当前更新'}else if(s.pred.includes(i)){cls=restricted?(s.anc.has(i)?'ancestor':'removed'):'predecessor';meaning=restricted?(s.anc.has(i)?'保留的祖先':'移除的前序项'):'保留的前序项'}out+='<button class="node '+cls+'" style="left:'+p.pos[i][0]+'%;top:'+p.pos[i][1]+'%" data-agent="'+i+'" aria-label="智能体 '+i+'，'+meaning+'，点击选择" aria-pressed="'+(i===s.target)+'">'+i+'</button>'}graph.innerHTML=out;if(hadFocus&&focusId!==undefined)graph.querySelector('[data-agent="'+focusId+'"]').focus();}
function renderMethod(){const s=selection(state.preset,state.order,state.step);$('full-count').textContent=s.pred.length;$('kept-count').textContent=s.kept.length;$('removed-count').textContent=s.removed.length;$('target-label').textContent=s.target;$('full-factor-count').textContent=s.pred.length+' 项';$('restricted-factor-count').textContent=s.kept.length+' 项';$('full-factor').innerHTML=productMarkup(s.pred,false);$('restricted-factor').innerHTML=productMarkup(s.kept,true);renderGraph('graph-full',false,s);renderGraph('graph-restricted',true,s);const wasStep=document.activeElement?.dataset?.step;$('order-track').innerHTML=state.order.map((n,i)=>'<button class="order-step '+(i===state.step?'current':i<state.step?'past':'')+'" data-step="'+i+'" aria-label="第 '+(i+1)+' 步：更新智能体 '+n+'" aria-pressed="'+(i===state.step)+'">'+n+'</button>').join('');if(wasStep!==undefined)$('order-track').querySelector('[data-step="'+wasStep+'"]').focus();$('order-step-label').textContent='第 '+(state.step+1)+' / 9 步';$('previous').disabled=state.step===0;$('next').disabled=state.step===8;$('preset-note').textContent=PRESETS[state.preset].note;const path=[s.target];let cur=s.target;while(true){const edge=PRESETS[state.preset].edges.find(e=>e[1]===cur);if(!edge)break;cur=edge[0];path.unshift(cur)}$('path-label').textContent=path.join(' → ');$('selection-explanation').textContent=s.target===0?'根节点首先更新，前序乘积与祖先乘积都为空，按约定等于 1。':s.removed.length?'智能体 '+s.target+' 的祖先是 '+s.kept.join('、')+'。其余 '+s.removed.length+' 个前序比率不进入祖先乘积。':'所有 '+s.pred.length+' 个前序节点都是祖先，两种方法使用相同的前序乘积。';document.querySelectorAll('[data-preset]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.preset===state.preset));}
function pause(message){state.playing=false;clearTimeout(state.timer);state.timer=null;$('play').textContent='播放更新';if(message)$('play-status').textContent=message}
function selectStep(step){pause('已手动选择更新步骤');state.step=step;renderMethod();$('announcer').textContent='当前智能体 '+state.order[step]+'，保留 '+$('kept-count').textContent+' 个祖先比率。'}
function tick(){if(!state.playing)return;if(state.step<8){state.step++;renderMethod();$('play-status').textContent='正在更新智能体 '+state.order[state.step];state.timer=setTimeout(tick,1400)}else{pause('本轮顺序更新完成');$('announcer').textContent='本轮 9 个智能体更新演示完成。'}}
function switchTab(name){pause('演示已暂停');state.tab=name;for(const n of['method','mechanism','results']){$('tab-'+n).setAttribute('aria-selected',n===name);$('tab-'+n).tabIndex=n===name?0:-1;$(n+'-panel').hidden=n!==name}}
function exactMoments(k,q){const second=1+(2*q-1)**2;return{mean:1,restrictedVariance:4,fullVariance:5*second**k-1,ratio:(5*second**k-1)/4}}
function renderMechanism(){const k=Number($('nuisance-count').value),q=Number($('policy-shift').value)/100;const m=exactMoments(k,q);$('k-value').textContent=k;$('q-value').textContent=q.toFixed(2);$('variance-ratio').textContent=m.ratio.toFixed(2)+'×';$('full-var').textContent=m.fullVariance.toFixed(2);$('restricted-var').textContent='4.00';$('full-varbar').style.height='74%';$('restricted-varbar').style.height=(74/m.ratio)+'%';$('variance-note').textContent=k===0?'没有无关比率，两种估计量完全相同':q===.5?'策略未变化，所有比率都等于 1':'移除 '+k+' 个无关比率后的理论收益';$('variance-chart').setAttribute('aria-label','完整估计量方差 '+m.fullVariance.toFixed(2)+'，限制估计量方差 4；均值均为 1。')}
function ciChart(rows,subLabel){return'<div class="forest-chart" role="group" aria-label="胜率 IQM 与 95% bootstrap 置信区间">'+rows.map((r,i)=>{const col=displayName(r.name).startsWith('R-')?'var(--teal)':displayName(r.name).includes('HAPPO')||displayName(r.name)==='A2PO'?'var(--coral)':['var(--teal)','#56768d','#96713d'][i%3];return'<div class="forest-row" style="--series:'+col+'"><div class="series-name">'+displayName(r.name)+'<small>'+(subLabel?subLabel(r):r.n+' 个种子')+'</small></div><div class="ci-track" role="img" aria-label="'+displayName(r.name)+' IQM '+r.iqm.toFixed(3)+'，95% 区间 '+r.ci[0].toFixed(3)+' 至 '+r.ci[1].toFixed(3)+'"><div class="ci-line" style="left:'+r.ci[0]*100+'%;width:'+(r.ci[1]-r.ci[0])*100+'%"></div><div class="ci-point" style="left:'+r.iqm*100+'%"></div></div><div class="ci-value"><strong>'+r.iqm.toFixed(3)+'</strong><small>['+r.ci.map(x=>x.toFixed(3)).join(', ')+']</small></div></div>'}).join('')+'<div class="chart-axis"><span class="axis-empty"></span><div class="tick-row"><span>0</span><span>.25</span><span>.50</span><span>.75</span><span>1.0</span></div><span class="axis-title">胜率 IQM · 95% CI</span></div></div>'}
function kpis(a,b,c){return'<div class="result-kpis">'+[a,b,c].filter(Boolean).map(x=>'<div class="result-kpi"><strong>'+x[0]+'</strong><span>'+x[1]+'</span></div>').join('')+'</div>'}
function resultHeader(title,desc,tag){return'<div class="result-header"><div><h3>'+title+'</h3><p>'+desc+'</p></div><span class="tag teal">'+tag+'</span></div>'}

const fmt=(v,n=3)=>v===null||v===undefined?'—':Number(v).toFixed(n);
const sci=v=>v===null||v===undefined?'—':Number(v).toExponential(2);
const pct=v=>fmt(v*100,2)+'%';
const ciText=(a,b,n=3)=>'['+fmt(a,n)+', '+fmt(b,n)+']';
function table(headers,rows){return'<p class="table-scroll-hint">左右滑动查看完整表格</p><div class="data-table-wrap" tabindex="0" role="region" aria-label="可横向滚动的数据表"><table class="data-table"><thead><tr>'+headers.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'}
function note(key,text){return'<div class="protocol"><strong>实验口径</strong><p>'+text+'</p></div><details class="group-sources"><summary>本项数据来源</summary>'+EVIDENCE.groups[key].sources.map(path=>'<code>'+path+'</code>').join('')+'</details>'}
function pairTable(tasks,isReturn=false){return table(['任务','HAPPO IQM [95% CI]','R-HAPPO IQM [95% CI]',...(isReturn?[]:['PoI'])],tasks.map(t=>[t.task,...['HAPPO','R-HAPPO'].map(name=>{const r=t.rows.find(x=>x.name===name);const n=isReturn?0:3;return fmt(r.iqm,n)+'<small>'+ciText(...r.ci,n)+' · '+r.n+' seeds</small>'}),...(isReturn?[]:[fmt(t.poi.probability_of_improvement,2)])]))}
function readout(text){return'<p class="result-readout">'+text+'</p>'}
function renderResults(){
 const focused=document.activeElement?.id;
 const d=EVIDENCE.groups[state.result];let html='';
 switch(state.result){
 case'primary':{
  const rows=d.rows;const diff=rows[1].iqm-rows[0].iqm;const p=d.paired[0];
  html=resultHeader('SMAC · 27m_vs_30m','27 个协作智能体，对抗 30 个敌方单位。','10 个配对种子')+
   kpis(['+'+fmt(diff*100,1)+' pp','胜率 IQM 差值'],[fmt(d.poi.probability_of_improvement,2),'PoI · '+ciText(d.poi.ci_low,d.poi.ci_high,2)],['10M','每条训练的环境步数'])+
   ciChart(rows)+readout('R-HAPPO 的胜率 IQM 为 <strong>'+fmt(rows[1].iqm)+'</strong>，HAPPO 为 <strong>'+fmt(rows[0].iqm)+'</strong>。平均配对差为 +'+fmt(p.mean_paired_difference)+'，95% CI '+ciText(p.mean_paired_ci_low,p.mean_paired_ci_high)+'；'+p.positive_pairs+'/10 个配对种子回报提高。')+
   note('primary','端点为训练末十次评估胜率的中位数；IQM 与 PoI 采用 20,000 次 bootstrap。十种子描述性汇总合并种子 1–5 的探索性队列和种子 6–10 的独立冻结队列；原始队列标签保留在导出数据中。');break}
 case'order':{
  const restriction=d.contrasts.find(x=>x.contrast==='factor_reduction'),schedule=d.contrasts.find(x=>x.contrast==='scheduling');
  html=resultHeader('顺序与比率选择的独立作用','同样的拓扑顺序，分别使用完整与祖先比率。','种子 6–10')+
   kpis(['+'+fmt(restriction.mean_paired_difference),'同顺序限制的平均配对收益'],[fmt(restriction.probability_of_improvement,2),'同顺序限制的 PoI'],[fmt(schedule.mean_paired_difference),'只改变顺序的平均配对收益'])+
   ciChart(d.rows)+readout('固定拓扑顺序后，R-HAPPO 的中心结果高于完整比率对照；顺序变化与比率选择在这组三臂实验中分别检验。')+
   note('order','27m_vs_30m，五个配对种子，每条 10M。三个版本共享匹配协议；上方差值采用逐种子配对均值，图中为跨种子 IQM。');break}
 case'composition':
  html=resultHeader('结构限制与基础优化器组合','在每个优化器内部比较完整版本与限制版本。','各 5 个种子')+
   '<h4 class="subheading">clip-HAPPO</h4>'+ciChart(d.clip)+'<h4 class="subheading">A2PO</h4>'+ciChart(d.a2po)+
   readout('R-A2PO 的 IQM 为 '+fmt(d.a2po.find(x=>x.name==='R-A2PO').iqm)+'，A2PO 为 '+fmt(d.a2po.find(x=>x.name==='A2PO').iqm)+'；PoI '+fmt(d.a2po_poi.probability_of_improvement,2)+'，95% CI '+ciText(d.a2po_poi.ci_low,d.a2po_poi.ci_high,2)+'。clip-HAPPO 组的 PoI 为 '+fmt(d.clip_poi.probability_of_improvement,2)+'。')+
   note('composition','27m_vs_30m，各组五个种子、10M。裁剪、更新循环和基础优化器配置按各自实验协议保留；两组采用组内比较。');break;
 case'graph':
  html=resultHeader('图结构敏感性','三棵九节点树；改变森林形状，比较端到端结果。','各 5 个种子')+
   ciChart(d.rows,r=>'深度 '+r.depth+' · 整轮保留 '+r.retained+' 项')+
   readout('平衡树与宽星形的中心结果接近，深链中心更低。结构既决定保留项数，也决定被保留的交互范围。')+
   note('graph','27m_vs_30m，10M；深度按根到最深节点的边数计算，整轮完整前序乘积合计 351 项。保留项数从仓库图配置计算；九节点演示采用平衡森林的第一棵树。');break;
 case'smac':
  html=resultHeader('其他 SMAC 地图','同时展示各地图的回报与区间。','各 5 个种子')+pairTable(d.tasks)+
   readout('各地图呈现不同的中心变化，结合置信区间观察跨任务适用范围。')+
   note('smac','3s5z、3s5z_vs_3s6z 的预算为 10M；MMM2 为 20M。端点 IQM 与 95% bootstrap CI；PoI 比较 R-HAPPO 与 HAPPO。');break;
 case'mujoco':{
  const ant=d.ant.filter(x=>x.metric==='variance_ratio').sort((a,b)=>a.removed_ratios-b.removed_ratios);
  html=resultHeader('连续控制与同 rollout 诊断','回报统计与重要性因子诊断并列呈现。','各 6 个种子')+
   pairTable(d.tasks,true)+'<h4 class="subheading">Ant · 完整 / 限制因子方差比</h4>'+
   table(['移除比率数','方差比 IQM','95% bootstrap CI'],ant.map(r=>[r.removed_ratios,fmt(r.iqm,2)+'×',ciText(r.ci_low,r.ci_high,2)]))+
   readout('Ant 因子方差降低，端到端回报中心略低；Walker2d 回报区间重叠。HalfCheetah 的链结构保留全部前序项，两组配对轨迹一致。')+
   note('mujoco','回报采用 10M 末段端点统计，表格显示整数，原精度保留在 JSON。Ant 诊断衡量重要性因子的方差。历史任务别名 Ant-v2 / Walker2d-v2 / HalfCheetah-v2 对应发布兼容管线的 Gymnasium v5 环境；环境身份与历史记录范围见导出字段 environment_identity。');break}
 case'e1':{
  const labels={full:'Full',semantic:'Semantic',random:'Random'};
  html=resultHeader('27m 主地图 · 三臂机制检验','同初始化、同合法顺序，比较完整、语义与数量匹配随机 mask。','探索性 · 3 配对种子')+
   kpis(...Object.entries(d.means).map(([key,value])=>[pct(value),labels[key]+' · 端点平均胜率']))+
   table(['种子','Full','Semantic','Random'],d.endpoints.map(r=>[r.seed,...['full','semantic','random'].map(k=>pct(r[k]))]))+
   '<h4 class="subheading">实际 actor 梯度诊断 · 跨种子中位数</h4>'+
   table(['检查点','Full / Semantic 协方差迹比','Full / Random 协方差迹比','ESS · F / S / R','Semantic 样本均值差 / 配对 RMS'],d.stages.map(r=>[fmt(r.step/1e6,1)+'M',fmt(r.full_to_semantic_covariance_ratio),fmt(r.full_to_random_covariance_ratio),[r.full_ess_fraction,r.semantic_ess_fraction,r.random_ess_fraction].map(x=>fmt(x)).join(' / '),pct(r.semantic_relative_mean_gap)+' / '+pct(r.semantic_paired_rms_relative)]))+
   readout('Semantic 与 Random 均呈现降噪和 ESS 改善；该三种子端点均值依次为 Random、Semantic、Full。样本均值差与配对 RMS 同量级，总体均值位移尚未分辨。')+
   note('e1','种子 11–13，各臂 10M。先取每种子末十次评估胜率的中位数，再对三个配对种子取算术均值；Full 整轮 351 项，Semantic 与动态数量匹配 Random 均为 48 项。诊断固定成功 Semantic 的 1M / 5M / 9.5M 来源，每个来源使用 16 个独立 buffer、每 actor 32 个随机 mask。协方差迹基于全部 27 个 actor 的 buffer 平均梯度；配对 RMS 与样本均值差使用相同缓冲区配对归约。');break}
 case'grf':
  html=resultHeader('GRF · 高难度反击','原生 win 指标；峰值与固定端点采用独立口径。','探索性 · 5 个种子')+
   kpis(...d.arms.map(r=>[pct(r.peak.mean),r.name+' · 最大跨种子平均胜率']))+
   table(['方法','最大五种子平均胜率','峰值所在步数','固定端点平均胜率'],d.arms.map(r=>[r.name,pct(r.peak.mean),fmt(r.peak.step/1e6,4)+'M',pct(r.endpoint_mean)]))+
   readout('R-HAPPO 的最大跨种子平均胜率为 '+pct(d.arms[1].peak.mean)+'，HAPPO 为 '+pct(d.arms[0].peak.mean)+'；MAPPO 为 '+pct(d.arms[2].peak.mean)+'。各方法的峰值分别在共同评估网格上选取。')+
   note('grf','环境 '+d.scenario.env_name+'，'+d.scenario.number_of_left_players_agent_controls+' 名受控左侧球员。五个种子，请求预算 5M，实际末步 5,004,800。共同网格含 48 个评估时刻（102,400–4,915,200）；先对五种子取均值，再沿时间取最大值。固定端点先取每个种子末十次共同评估的中位数，再跨种子取算术均值；论文对应端点表采用 IQM。完整十五份历史科学配置随数据导出。');break;
 case'gap':{
  const family=state.gapFamily||'gap_stress',scale=state.gapScale??4;
  const rows=d[family].filter(r=>r.scale===scale);
  html=resultHeader('分解实际梯度差距','已知总体的受控任务：逐项切换优势、裁剪与数据复用。','每格 128 次外层拟合')+
   '<div class="evidence-filters"><label>实验族<select id="gap-family"><option value="gap_stress" '+(family==='gap_stress'?'selected':'')+'>固定 RMS 压力实验</option><option value="gap_factorial" '+(family==='gap_factorial'?'selected':'')+'>原拟合位移实验</option></select></label><label>策略变化幅度<select id="gap-scale">'+[0,1,4].map(x=>'<option value="'+x+'" '+(x===scale?'selected':'')+'>'+d.scale_labels[family][x]+'</option>').join('')+'</select></label></div>'+
   table(['优势','裁剪','数据','条件期望梯度差范数','样本均值差范数','Full / 限制协方差迹'],rows.map(r=>[r.advantage==='exact_joint'?'Exact joint':'GAE',r.clip?'开':'关',r.reuse?'复用':'独立',sci(r.conditional_gradient_gap_norm),sci(r.observed_mean_gap_norm),r.full_cov_trace===null?'—':fmt(r.full_cov_trace/r.restricted_cov_trace)]))+
   readout('条件期望梯度差通过精确总体求和计算；样本均值差还包含抽样波动。每个实验族保留 24 个条件，切换幅度即可查看。')+
   note('gap','三智能体、两步受控任务。条件差取每次外层拟合后的总体梯度差范数再求均值；样本均值差取样本平均梯度差的范数再跨拟合求均值。MSE 参照同一拟合条件的 Full 总体 surrogate 梯度。fresh 使用 16 个独立 buffer；复用条件协方差未估计，以“—”表示。两实验族的幅度定义分别为拟合位移倍数与固定 RMS，原始 CI 和所有格数值均保留在导出数据中。');break}
 case'structure':{
  const budget=state.graphBudget||200000;const labels={full:'Full',drop_02:'遗漏边 0→2',drop_12:'遗漏边 1→2',drop_both:'遗漏两条真边',add_one:'增加一条边',add_two:'增加两条边'};
  html=resultHeader('共父结构与图误设','受控四智能体任务，分别观察结构精确性与学习结果。','独立结构检验')+
   kpis([sci(d.safe_full_gradient_gap),'DAG-safe 与 Full 最大精确梯度差'],[String(d.enumeration.graphs),'候选 DAG · 枚举审计'],['20','图误设的新配对种子'])+
   '<h4 class="subheading">共父学习：DAG-safe − Ancestor</h4>'+
   table(['耦合 κ','平均配对端点差','95% bootstrap CI'],d.coparent.filter(r=>r.contrast==='dag_safe-minus-ancestor').sort((a,b)=>a.kappa-b.kappa).map(r=>[fmt(r.kappa,1),sci(r.paired_mean_difference),'['+sci(r.ci_low)+', '+sci(r.ci_high)+']']))+
   '<h4 class="subheading">图误设：相对正确图的端点差</h4><div class="evidence-filters"><label>训练预算<select id="graph-budget"><option value="200000" '+(budget===200000?'selected':'')+'>200K</option><option value="1000000" '+(budget===1000000?'selected':'')+'>1M</option></select></label></div>'+
   table(['条件','平均配对差','95% bootstrap CI'],d.graph_errors.filter(r=>r.budget===budget).map(r=>[labels[r.arm]||r.arm,sci(r.mean_delta),'['+sci(r.ci_low)+', '+sci(r.ci_high)+']']))+
   readout('共父任务的 DAG-safe 精确梯度保持总体等价，回报差区间跨越零。遗漏真边的早期学习差距随训练预算变化；200K 与 1M 两个窗口共同保留。')+
   note('structure','共父学习：三种耦合 × 三臂 × 十种子，每条 200K；端点为末五次精确策略回报评估的均值。图误设：七臂 × 二十个新配对种子，每条 1M，同时观察 200K；端点相对正确图做配对 bootstrap。精确回报按折扣时域归一化。64 图枚举审计单列，含 '+d.enumeration.true_edge_supergraphs+' 个包含真边的超图。');break}
 }
 $('result-content').innerHTML=html;
 if(['gap-family','gap-scale','graph-budget'].includes(focused))$(focused)?.focus();
 $('result-picker').value=state.result;
 document.querySelectorAll('[data-result]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.result===state.result));
}
document.querySelectorAll('[role=tab]').forEach(b=>{b.addEventListener('click',()=>switchTab(b.id.slice(4)));b.addEventListener('keydown',e=>{const tabs=[...document.querySelectorAll('[role=tab]')];const idx=tabs.indexOf(b);let next;if(e.key==='ArrowRight')next=(idx+1)%3;if(e.key==='ArrowLeft')next=(idx+2)%3;if(e.key==='Home')next=0;if(e.key==='End')next=2;if(next!==undefined){e.preventDefault();tabs[next].focus();switchTab(tabs[next].id.slice(4))}})});
document.querySelectorAll('[data-preset]').forEach(b=>b.addEventListener('click',()=>{pause('已切换为'+PRESETS[b.dataset.preset].name);state.preset=b.dataset.preset;state.order=[0,1,2,3,4,5,6,7,8];state.step=8;renderMethod()}));
['graph-full','graph-restricted'].forEach(id=>$(id).addEventListener('click',e=>{const b=e.target.closest('[data-agent]');if(b)selectStep(state.order.indexOf(Number(b.dataset.agent)))}));
$('order-track').addEventListener('click',e=>{const b=e.target.closest('[data-step]');if(b)selectStep(Number(b.dataset.step))});
$('new-order').addEventListener('click',()=>{pause();const target=state.order[state.step];const old=state.order.join(',');for(let attempt=0;attempt<20;attempt++){state.order=legalOrder(PRESETS[state.preset].edges);if(state.order.join(',')!==old)break}state.step=state.order.indexOf(target);renderMethod();$('play-status').textContent=state.preset==='chain'?'链结构只有一个合法更新顺序':'已切换合法顺序，保持当前智能体不变'});
$('reset').addEventListener('click',()=>selectStep(0));$('previous').addEventListener('click',()=>selectStep(Math.max(0,state.step-1)));$('next').addEventListener('click',()=>selectStep(Math.min(8,state.step+1)));$('play').addEventListener('click',()=>{if(state.playing){pause('演示已暂停');return}state.playing=true;$('play').textContent='暂停更新';if(state.step===8)state.step=0;renderMethod();$('play-status').textContent='正在更新智能体 '+state.order[state.step];state.timer=setTimeout(tick,1400)});
$('nuisance-count').addEventListener('input',renderMechanism);$('policy-shift').addEventListener('input',renderMechanism);document.querySelectorAll('[data-result]').forEach(b=>b.addEventListener('click',()=>{state.result=b.dataset.result;renderResults()}));
$('source-link').addEventListener('click',()=>{$('sources').open=true;$('sources').scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth',block:'start'});$('sources').querySelector('summary').focus({preventScroll:true})});
$('download-data').addEventListener('click',()=>{const blob=new Blob([JSON.stringify(EVIDENCE,null,2)],{type:'application/json;charset=utf-8'}),url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='rhappo-showcase-evidence.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);$('announcer').textContent='实验数据 JSON 已生成，可保存到本地。'});
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause('页面隐藏，演示已暂停')});
$('result-picker').addEventListener('change',e=>{state.result=e.target.value;renderResults()});
$('result-content').addEventListener('change',e=>{if(e.target.id==='gap-family'){state.gapFamily=e.target.value;renderResults()}if(e.target.id==='gap-scale'){state.gapScale=Number(e.target.value);renderResults()}if(e.target.id==='graph-budget'){state.graphBudget=Number(e.target.value);renderResults()}});
$('data-version').textContent=EVIDENCE.version+' · '+EVIDENCE.date;
$('source-manifest').innerHTML=EVIDENCE.sources.map(r=>'<p><code>'+r.path+'</code><small>'+r.bytes.toLocaleString()+' bytes'+(r.rows===undefined?'':' · '+r.rows+' rows')+'</small><code class="hash">'+r.sha256+'</code></p>').join('');

function restoreView(){
 const q=new URLSearchParams(location.search);
 if(Object.hasOwn(PRESETS,q.get('preset')))state.preset=q.get('preset');
 const order=(q.get('order')||'').split(',').map(Number);
 if(order.length===9&&new Set(order).size===9&&order.every(n=>Number.isInteger(n)&&n>=0&&n<9)&&PRESETS[state.preset].edges.every(([a,b])=>order.indexOf(a)<order.indexOf(b)))state.order=order;
 if(q.has('step')&&/^[0-8]$/.test(q.get('step')))state.step=Number(q.get('step'));
 if(Object.hasOwn(EVIDENCE.groups,q.get('result')))state.result=q.get('result');
 for(const [key,id,min,max,step]of[['k','nuisance-count',0,8,1],['q','policy-shift',50,85,5]]){
  const v=Number(q.get(key));if(q.has(key)&&Number.isInteger(v)&&v>=min&&v<=max&&v%step===0)$(id).value=v;
 }
 if(['gap_stress','gap_factorial'].includes(q.get('family')))state.gapFamily=q.get('family');
 if(q.has('scale')&&[0,1,4].includes(Number(q.get('scale'))))state.gapScale=Number(q.get('scale'));
 if([200000,1000000].includes(Number(q.get('budget'))))state.graphBudget=Number(q.get('budget'));
 const tab=['method','mechanism','results'].includes(q.get('tab'))?q.get('tab'):'method';
 switchTab(tab);
}
document.querySelectorAll('[data-language]').forEach(link=>{
 const selected=link.dataset.language===(document.documentElement.lang==='en'?'en':'zh');
 if(selected)link.setAttribute('aria-current','page');
 link.addEventListener('click',()=>{
  const next=new URL(link.getAttribute('href'),location.href);
  const values={tab:state.tab,result:state.result,preset:state.preset,step:state.step,order:state.order.join(','),k:$('nuisance-count').value,q:$('policy-shift').value,family:state.gapFamily||'gap_stress',scale:state.gapScale??4,budget:state.graphBudget||200000};
  for(const [key,value]of Object.entries(values))next.searchParams.set(key,value);
  link.href=next.href;
 });
});
restoreView();

renderMethod();renderMechanism();renderResults();
