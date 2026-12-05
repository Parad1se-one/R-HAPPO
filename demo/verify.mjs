// Zero-dependency JavaScript verification: node demo/verify.mjs
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
const html=fs.readFileSync(new URL('./index.html',import.meta.url),'utf8');
const source=html.match(/<script>([\s\S]*?)<\/script>/)[1];
new vm.Script(source);
const evidence=JSON.parse(html.match(/<script id="rhappo-evidence" type="application\/json">([\s\S]*?)<\/script>/)[1]);
const english=fs.readFileSync(new URL('./index.en.html',import.meta.url),'utf8');
new vm.Script(english.match(/<script>([\s\S]*?)<\/script>/)[1]);
assert.deepEqual(JSON.parse(english.match(/<script id="rhappo-evidence" type="application\/json">([\s\S]*?)<\/script>/)[1]),evidence);
assert(english.includes('<html lang="en">'));
assert.deepEqual(evidence,JSON.parse(fs.readFileSync(new URL('./evidence.json',import.meta.url),'utf8')));
const code=source.slice(source.indexOf('const PRESETS='),source.indexOf('function productMarkup'))+'\n'+source.slice(source.indexOf('function exactMoments('),source.indexOf('function renderMechanism('))+'\nglobalThis.api={PRESETS,selection,legalOrder,exactMoments};';
const context={EVIDENCE:evidence};vm.runInNewContext(code,context);
const {PRESETS,selection,legalOrder,exactMoments}=context.api;
let checks=0;
for(const preset of Object.keys(PRESETS))for(let trial=0;trial<100;trial++){
 const order=legalOrder(PRESETS[preset].edges);
 assert.equal(new Set(order).size,9);checks++;
 for(const [a,b]of PRESETS[preset].edges){assert(order.indexOf(a)<order.indexOf(b));checks++}
 for(let i=0;i<9;i++){
  const s=selection(preset,order,i);assert.equal(s.pred.length,s.kept.length+s.removed.length);checks++;
  if(preset==='chain'){assert.equal(s.removed.length,0);checks++}
  if(preset==='star'){assert.equal(s.kept.length,i?1:0);checks++}
 }
}
assert.deepEqual(Array.from(selection('tree',[0,1,2,3,4,5,6,7,8],8).kept),[0,1,4]);
for(let k=0;k<=8;k++)for(const q of[.5,.55,.6,.65,.7,.75,.8,.85]){
 let mean=0,second=0;
 for(let mask=0;mask<2**k;mask++){
  let factor=1;for(let j=0;j<k;j++)factor*=mask&(1<<j)?2*q:2*(1-q);
  for(const y of[-1,3]){mean+=y*factor/2**(k+1);second+=(y*factor)**2/2**(k+1)}
 }
 const m=exactMoments(k,q);
 assert(Math.abs(mean-m.mean)<1e-10);assert(Math.abs(second-mean**2-m.fullVariance)<1e-9);assert(m.ratio>=1-1e-12);checks+=3;
}
assert.equal(Object.keys(evidence.groups).length,10);
console.log(JSON.stringify({status:'PASS',checks,enumeratedModels:72,structureTrials:300,syntax:'PASS',embeddedEvidence:'PASS'},null,2));
