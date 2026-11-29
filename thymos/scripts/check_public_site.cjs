/* Parse all release scripts and validate the app/data contract, no npm packages. */
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const root = process.argv[2];
assert(root, 'Pass the staged site directory');
const context = vm.createContext({window:{}});
for (const name of ['data.js','replay.js','groups.js']) {
  const source = fs.readFileSync(path.join(root,name),'utf8');
  new vm.Script(source,{filename:name}).runInContext(context);
}
for (const name of ['THYMOS','REPLAY','GROUPS']) assert.equal(context.window[name].public_demo,true);
const html = fs.readFileSync(path.join(root,'index.html'),'utf8');
let scripts = 0;
for (const match of html.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/gi)) {
  const src = match[1].match(/\bsrc="([^"]+)"/);
  if (src) assert(fs.existsSync(path.join(root,src[1])), 'Missing local script: '+src[1]);
  else { new vm.Script(match[2],{filename:'inline-'+(++scripts)}); }
}
assert(scripts >= 2);
assert(!/\bfetch\s*\(|\bXMLHttpRequest\b|\bWebSocket\b|\bsendBeacon\b/.test(html));
assert(!/https?:\/\/[^"'\s<>]+\.(?:css|js)/.test(html), 'No external script or stylesheet dependencies');
assert(!/Synthetic demo|invented values/i.test(html), 'No synthetic-demo banner');
assert(html.includes("connect-src 'none'"));
// Replay coordinates and topic grids must stay finite and fully populated.
const data = context.window.THYMOS;
for (const chamber of data.chambers) {
  assert(data.yearly.data[chamber.id].length >= 10);
  assert(Number.isFinite(data.trends.data[chamber.id].w.slope));
  assert.equal(data.horizon.data.filter(row=>row.s===chamber.id).length,10);
}
// Exercise the renderers using a minimal DOM, without launching a browser.
// This checks fixture contracts, not visual layout or animation behavior.
Object.assign(context,context.window);
context.window = context;
const nodes = new Map();
function element() {
  return {
    innerHTML:'',textContent:'',hidden:true,value:'',dataset:{},children:[],style:{},
    classList:{add(){},remove(){},contains(){return false;},toggle(){}},
    setAttribute(){},addEventListener(){},appendChild(){},remove(){},focus(){},
    querySelectorAll(){return [];},querySelector(selector){return get(selector);},
    getBoundingClientRect(){return {top:0,height:100};},scrollTo(){},
  };
}
function get(selector) {
  if (!selector.startsWith('#') && selector !== 'body') return null;
  if (selector === '#mtext') return null; // the public scoring card has no input
  if (!nodes.has(selector)) nodes.set(selector,element());
  return nodes.get(selector);
}
Object.assign(context,{
  document:{
    body:get('body'),documentElement:element(),querySelector:get,
    querySelectorAll(){return [];},getElementById(id){return get('#'+id);},
    createElement:element,addEventListener(){},
  },
  location:{hash:'',reload(){}},history:{length:1,back(){},
    pushState(a,b,url){context.location.hash=url;},replaceState(a,b,url){context.location.hash=url;}},
  addEventListener(){},matchMedia(){return {matches:true};},
  MutationObserver:class {observe(){}},
  requestAnimationFrame(){},cancelAnimationFrame(){},setTimeout(){},clearTimeout(){},
  setInterval(){},clearInterval(){},performance:{now(){return 0;}},
  URLSearchParams,atob:s=>Buffer.from(s,'base64').toString('binary'),
});
for (const match of html.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/gi)) {
  if (!match[1].includes('src=')) new vm.Script(match[2]).runInContext(context,{timeout:5000});
}
const routes = [
  ['0','Welcome back'],['r','How did the tone'],['a/courbes','anger'],
  ['p/regime','relative majority'],['p/groupes/italia/2020','group'],['p/groupes/assemblee/2011','group'],
  ['t/att','theme'],['t/anger','theme'],['5/00','2027'],['5/11','2027'],
  ['7','Can we trust'],['8','Speech scoring'],
];
for (const [route,expected] of routes) {
  context.location.hash='#/'+route;
  vm.runInContext('LASTPATH=null;route();',context,{timeout:5000});
  const rendered = get('#view').innerHTML;
  assert(rendered.toLowerCase().includes(expected.toLowerCase()),'Missing screen content: '+route);
  assert(!rendered.includes('NaN'),'Invalid chart number: '+route+' '+rendered.slice(Math.max(0,rendered.indexOf('NaN')-200),rendered.indexOf('NaN')+40));
}
console.log('Public release verified: '+scripts+' inline scripts; '+routes.length+
  ' screen renderers; 5 chambers, 10 topics; aggregate results only. Layout and animations need browser QA.');
