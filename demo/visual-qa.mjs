// Optional browser acceptance. Install Playwright separately or set RHAPPO_PLAYWRIGHT_MODULE.
import fs from 'node:fs/promises';
import path from 'node:path';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';
const {chromium}=await import(process.env.RHAPPO_PLAYWRIGHT_MODULE||'playwright');
const out=path.resolve(process.env.RHAPPO_DEMO_QA_DIR||fileURLToPath(new URL('../outputs/demo-qa/',import.meta.url)));
await fs.mkdir(out,{recursive:true});
const url=process.env.RHAPPO_DEMO_URL||new URL('./index.html',import.meta.url).href;
const allowedOrigin=/^https?:/.test(url)?new URL(url).origin:null;
const evidence=JSON.parse(await fs.readFile(new URL('./evidence.json',import.meta.url),'utf8'));
const result={status:'RUNNING',url:url.startsWith('file:')?'file://demo/index.html':url,errors:[],externalRequests:[],views:[],checks:[]};
const launch={headless:true};
if(process.env.RHAPPO_BROWSER_EXECUTABLE)launch.executablePath=process.env.RHAPPO_BROWSER_EXECUTABLE;
const browser=await chromium.launch(launch);
try{
 const page=await browser.newPage({viewport:{width:1440,height:1060},deviceScaleFactor:1,acceptDownloads:true});
 page.on('pageerror',e=>result.errors.push(String(e)));
 page.on('console',message=>{if(message.type()==='error')result.errors.push(message.text())});
 page.on('response',response=>{if(response.status()>=400)result.errors.push('HTTP '+response.status()+' '+response.url())});
 page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==allowedOrigin)result.externalRequests.push(r.url())});
 await page.goto(url);
 await page.locator('#graph-full .node').first().waitFor();
 const keys=Object.keys(evidence.groups);
 async function choose(key){
  if(await page.locator('#result-picker').isVisible())await page.locator('#result-picker').selectOption(key);
  else await page.locator('[data-result="'+key+'"]').click();
 }
 async function layout(name,width){
  const data=await page.evaluate(()=>({viewport:innerWidth,scrollWidth:document.documentElement.scrollWidth,panels:[...document.querySelectorAll('[role=tabpanel]')].filter(x=>!x.hidden).length}));
  assert(data.scrollWidth<=width,name+': '+JSON.stringify(data));assert.equal(data.panels,1);result.views.push({name,...data});
 }
 for(const width of[1440,1024,768,390,320]){
  await page.setViewportSize({width,height:width<600?844:1060});
  for(const tab of['method','mechanism','results']){
   await page.locator('#tab-'+tab).click();
   await layout(width+'-'+tab,width);
   await page.screenshot({path:path.join(out,width+'-'+tab+'.png'),fullPage:true});
  }
  for(const key of keys){await choose(key);assert((await page.locator('#result-content').innerText()).length>250);await layout(width+'-'+key,width)}
  await choose('primary');
 }
 await page.setViewportSize({width:1440,height:1060});
 await page.locator('#tab-method').click();
 assert.equal(await page.locator('#full-count').textContent(),'8');assert.equal(await page.locator('#kept-count').textContent(),'3');
 await page.locator('#graph-restricted [data-agent="4"]').click();assert.equal(await page.locator('#kept-count').textContent(),'2');
 await page.locator('[data-preset="chain"]').click();assert.equal(await page.locator('#removed-count').textContent(),'0');
 await page.locator('#new-order').click();assert.match(await page.locator('#play-status').textContent(),/只有一个/);
 await page.locator('[data-preset="star"]').click();assert.equal(await page.locator('#kept-count').textContent(),'1');
 await page.locator('[data-preset="tree"]').click();await page.locator('#new-order').click();
 const order=await page.locator('.order-step').allTextContents();
 for(const [a,b]of evidence.presets.tree.edges)assert(order.indexOf(String(a))<order.indexOf(String(b)));
 await page.locator('#reset').click();assert(await page.locator('#previous').isDisabled());
 await page.locator('#play').click();await page.waitForFunction(()=>document.getElementById('full-count').textContent==='1');await page.locator('#play').click();
 assert.equal(await page.locator('#play').textContent(),'播放更新');result.checks.push('Graph presets, node selection, legal order, step/reset/play/pause');
 await page.locator('#tab-mechanism').click();
 await page.locator('#nuisance-count').fill('0');await page.locator('#nuisance-count').dispatchEvent('input');assert.equal(await page.locator('#variance-ratio').textContent(),'1.00×');
 await page.locator('#nuisance-count').fill('8');await page.locator('#policy-shift').fill('85');await page.locator('#policy-shift').dispatchEvent('input');
 assert.equal(await page.locator('#variance-ratio').textContent(),((5*1.49**8-1)/4).toFixed(2)+'×');
 await page.locator('#policy-shift').fill('50');await page.locator('#policy-shift').dispatchEvent('input');assert.equal(await page.locator('#variance-ratio').textContent(),'1.00×');result.checks.push('Exact-model slider extrema');
 await page.locator('#tab-results').click();
 for(const key of['e1','grf','gap','structure','composition']){
  await choose(key);await page.screenshot({path:path.join(out,'1440-result-'+key+'.png'),fullPage:true});
 }
 await choose('grf');const grf=await page.locator('#result-content').innerText();for(const value of['35.49%','1.21%','79.21%'])assert(grf.includes(value));
 await choose('e1');const e1=await page.locator('#result-content').innerText();for(const value of['69.80%','73.75%','77.59%','0.987'])assert(e1.includes(value));
 await choose('gap');
 for(const family of['gap_factorial','gap_stress'])for(const scale of['0','1','4']){
  await page.locator('#gap-family').focus();await page.locator('#gap-family').selectOption(family);
  assert.equal(await page.evaluate(()=>document.activeElement.id),'gap-family');
  await page.locator('#gap-scale').focus();await page.locator('#gap-scale').selectOption(scale);
  assert.equal(await page.evaluate(()=>document.activeElement.id),'gap-scale');
  assert.equal(await page.locator('.data-table tbody tr').count(),8);
  assert((await page.locator('.data-table').innerText()).includes('—'));
 }
 await choose('structure');await page.locator('#graph-budget').selectOption('1000000');assert.equal(await page.locator('.data-table').last().locator('tbody tr').count(),6);
 result.checks.push('Ten result categories; GRF/E1 values; six gap selections; graph-error budgets');
 await page.setViewportSize({width:390,height:844});
 for(const key of['e1','grf','gap','structure']){await choose(key);await page.screenshot({path:path.join(out,'390-result-'+key+'.png'),fullPage:true})}
 await page.locator('#source-link').click();assert(await page.locator('#sources').evaluate(el=>el.open));
 const downloadPromise=page.waitForEvent('download');await page.locator('#download-data').click();const download=await downloadPromise;
 const downloaded=path.join(out,'downloaded-evidence.json');await download.saveAs(downloaded);assert.deepEqual(JSON.parse(await fs.readFile(downloaded,'utf8')),evidence);
 result.checks.push('Source disclosure and exact evidence JSON export');
 await page.locator('#tab-method').focus();await page.keyboard.press('ArrowRight');assert.equal(await page.locator('#tab-mechanism').getAttribute('aria-selected'),'true');
 await page.emulateMedia({reducedMotion:'reduce'});assert(await page.evaluate(()=>matchMedia('(prefers-reduced-motion: reduce)').matches));
 result.checks.push('Keyboard main-tab navigation and reduced-motion preference');
 assert.equal(result.errors.length,0);assert.equal(result.externalRequests.length,0);result.status='PASS';
}catch(error){result.status='FAIL';result.failure=String(error);throw error}
finally{await fs.writeFile(path.join(out,'browser-checks.json'),JSON.stringify(result,null,2));await browser.close();console.log(JSON.stringify({...result,views:result.views.length},null,2))}
