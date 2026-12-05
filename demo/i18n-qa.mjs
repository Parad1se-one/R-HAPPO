// English layout, translation coverage and bidirectional state-preserving language navigation.
import fs from 'node:fs/promises';
import path from 'node:path';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';
const {chromium}=await import(process.env.RHAPPO_PLAYWRIGHT_MODULE||'playwright');
const out=path.resolve(process.env.RHAPPO_DEMO_QA_DIR||fileURLToPath(new URL('../outputs/demo-i18n-qa/',import.meta.url)));
await fs.mkdir(out,{recursive:true});
const url=process.env.RHAPPO_DEMO_URL||new URL('./index.en.html',import.meta.url).href;
const evidence=JSON.parse(await fs.readFile(new URL('./evidence.json',import.meta.url),'utf8'));
const origin=/^https?:/.test(url)?new URL(url).origin:null;
const result={status:'RUNNING',url:url.startsWith('file:')?'file://demo/index.en.html':url,errors:[],externalRequests:[],views:[],checks:[]};
const options={headless:true};if(process.env.RHAPPO_BROWSER_EXECUTABLE)options.executablePath=process.env.RHAPPO_BROWSER_EXECUTABLE;
const browser=await chromium.launch(options);
try{
 const page=await browser.newPage({viewport:{width:1440,height:1060},acceptDownloads:true});
 page.on('pageerror',e=>result.errors.push(String(e)));
 page.on('console',m=>{if(m.type()==='error')result.errors.push(m.text())});
 page.on('response',r=>{if(r.status()>=400)result.errors.push('HTTP '+r.status()+' '+r.url())});
 page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)result.externalRequests.push(r.url())});
 await page.goto(url);assert.equal(await page.locator('html').getAttribute('lang'),'en');
 async function choose(key){if(await page.locator('#result-picker').isVisible())await page.locator('#result-picker').selectOption(key);else await page.locator('[data-result="'+key+'"]').click()}
 async function clean(name,width){
  const d=await page.evaluate(()=>({width:innerWidth,scroll:document.documentElement.scrollWidth,text:document.body.innerText.replaceAll('中文',''),aria:[...document.querySelectorAll('[aria-label]')].map(e=>e.getAttribute('aria-label')).join('\n'),pseudo:[...document.querySelectorAll('.node.target,.variance-chart')].flatMap(el=>['::before','::after'].map(p=>getComputedStyle(el,p).content)).join('\n')}));
  assert(d.scroll<=width,name+': overflow '+d.scroll+'/'+width);
  assert(!/[\u4e00-\u9fff]/.test(d.text),name+': untranslated visible text '+d.text.match(/.{0,25}[\u4e00-\u9fff].{0,25}/)?.[0]);
  assert(!/[\u4e00-\u9fff]/.test(d.aria),name+': untranslated accessibility label');
  assert(!/[\u4e00-\u9fff]/.test(d.pseudo),name+': untranslated CSS-generated label');
  result.views.push({name,width,scrollWidth:d.scroll});
 }
 for(const width of[1440,1024,768,390,320]){
  await page.setViewportSize({width,height:width<600?844:1060});
  for(const tab of['method','mechanism','results']){
   await page.locator('#tab-'+tab).click();await clean(width+'-'+tab,width);
   await page.screenshot({path:path.join(out,width+'-'+tab+'.png'),fullPage:true});
  }
  for(const key of Object.keys(evidence.groups)){await choose(key);await clean(width+'-'+key,width)}
  await choose('primary');
 }
 await page.setViewportSize({width:1440,height:1060});
 await page.locator('#tab-method').click();
 for(const preset of['chain','star','tree']){await page.locator('[data-preset="'+preset+'"]').click();await page.locator('#new-order').click();await page.locator('#graph-restricted [data-agent="4"]').click();await clean('preset-'+preset,1440)}
 await page.locator('#reset').click();await clean('root-step',1440);await page.locator('#next').click();
 await page.locator('#play').click();await page.waitForFunction(()=>document.getElementById('full-count').textContent==='2');await page.locator('#play').click();assert.equal(await page.locator('#play').textContent(),'Play');
 await page.locator('[data-preset="star"]').click();await page.locator('#new-order').click();await page.locator('#order-track [data-step="5"]').click();
 const order=await page.locator('.order-step').allTextContents();
 await page.locator('#tab-mechanism').click();await page.locator('#nuisance-count').fill('8');await page.locator('#policy-shift').fill('85');await page.locator('#policy-shift').dispatchEvent('input');await clean('maximum-variance',1440);
 assert.equal(await page.locator('#variance-ratio').textContent(),((5*1.49**8-1)/4).toFixed(2)+'×');
 await page.locator('#tab-results').click();await choose('structure');await page.locator('#graph-budget').selectOption('1000000');
 await choose('gap');await page.locator('#gap-family').focus();await page.locator('#gap-family').selectOption('gap_factorial');await page.locator('#gap-scale').selectOption('1');await clean('gap-filter',1440);
 await page.locator('[data-language="zh"]').click();await page.waitForURL(/index\.html\?/);assert.equal(await page.locator('html').getAttribute('lang'),'zh-CN');
 assert.equal(await page.locator('#tab-results').getAttribute('aria-selected'),'true');assert.equal(await page.locator('#gap-family').inputValue(),'gap_factorial');assert.equal(await page.locator('#gap-scale').inputValue(),'1');
 await page.locator('[data-language="en"]').click();await page.waitForURL(/index\.en\.html\?/);assert.equal(await page.locator('html').getAttribute('lang'),'en');await clean('roundtrip-language',1440);
 assert.equal(await page.locator('#gap-family').inputValue(),'gap_factorial');assert.equal(await page.locator('#gap-scale').inputValue(),'1');
 await choose('structure');assert.equal(await page.locator('#graph-budget').inputValue(),'1000000');
 await page.locator('#tab-method').click();assert.deepEqual(await page.locator('.order-step').allTextContents(),order);assert.equal(await page.locator('#full-count').textContent(),'5');assert.equal(await page.locator('#kept-count').textContent(),'1');
 await page.locator('#tab-mechanism').click();assert.equal(await page.locator('#nuisance-count').inputValue(),'8');assert.equal(await page.locator('#policy-shift').inputValue(),'85');
 result.checks.push('English labels, graph interactions, exact model and state-preserving English–Chinese–English navigation');
 await page.locator('#tab-results').click();await choose('grf');let text=await page.locator('#result-content').innerText();for(const v of['35.49%','1.21%','79.21%','benchmark_academy_counterattack_hard'])assert(text.includes(v));
 await page.screenshot({path:path.join(out,'1440-grf.png'),fullPage:true});await choose('e1');text=await page.locator('#result-content').innerText();for(const v of['69.80%','73.75%','77.59%','population mean displacement remains unresolved'])assert(text.includes(v));
 await page.screenshot({path:path.join(out,'1440-e1.png'),fullPage:true});
 await page.setViewportSize({width:390,height:844});await choose('grf');await page.screenshot({path:path.join(out,'390-grf.png'),fullPage:true});await choose('e1');await page.screenshot({path:path.join(out,'390-e1.png'),fullPage:true});
 await page.locator('#source-link').click();assert(await page.locator('#sources').evaluate(e=>e.open));await clean('expanded-sources',390);
 const pending=page.waitForEvent('download');await page.locator('#download-data').click();const dl=await pending;const filename=path.join(out,'downloaded-evidence.json');await dl.saveAs(filename);assert.deepEqual(JSON.parse(await fs.readFile(filename,'utf8')),evidence);
 result.checks.push('Identical scientific values, protocol scope, sources and JSON export');
 const malformed=new URL(url);malformed.search='preset=bad&order=0,0,0&step=-1&k=99&q=0&tab=bad&result=bad';await page.goto(malformed.href);assert.equal(await page.locator('#full-count').textContent(),'8');assert.equal(await page.locator('#kept-count').textContent(),'3');
 await page.locator('#tab-method').focus();await page.keyboard.press('ArrowRight');assert.equal(await page.locator('#tab-mechanism').getAttribute('aria-selected'),'true');
 await page.emulateMedia({reducedMotion:'reduce'});assert(await page.evaluate(()=>matchMedia('(prefers-reduced-motion: reduce)').matches));
 result.checks.push('Malformed URL state fallback, keyboard tabs and reduced motion');
 assert.equal(result.errors.length,0);assert.equal(result.externalRequests.length,0);result.status='PASS';
}catch(e){result.status='FAIL';result.failure=String(e);throw e}
finally{await fs.writeFile(path.join(out,'browser-i18n-checks.json'),JSON.stringify(result,null,2));await browser.close();console.log(JSON.stringify({...result,views:result.views.length},null,2))}
