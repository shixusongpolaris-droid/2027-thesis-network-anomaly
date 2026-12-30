// Exercise browser lifecycle callbacks without synthesizing any production receipts.
const assert = require("node:assert/strict");
const handlers = {};
const register = (type, fn) => { handlers[type] = fn; };
global.window = {addEventListener:register, crypto:global.crypto};
let focused = true;
global.document = {hidden:false, visibilityState:"visible", hasFocus:()=>focused,
                   addEventListener:register, title:"isolated"};
global.location = {pathname:"/test", search:""};
const frames = [];
global.requestAnimationFrame = cb => frames.push(cb);
let attempts=0;
const receipts=[];
global.fetch = async (path, options) => {
  assert.equal(path,"/api/display_receipt");
  const body=JSON.parse(options.body);
  if (++attempts===1) return {ok:false,status:503};
  receipts.push(body);
  return {ok:true,json:async()=>({ok:true})};
};
require("../web/live-source.js");
const render = t => window.P1DisplayReceipt.reportAfterPaint({run_id:"test"}, {start:t}, "test");
const flush = async () => {
  while (frames.length) frames.shift()();
  await new Promise(resolve=>setImmediate(resolve));
};
(async()=>{
  render(15); render(15); await flush();
  await new Promise(resolve=>setTimeout(resolve,600));
  render(15); await flush();
  assert.deepEqual(receipts.map(r=>r.start_at),[15]);
  document.hidden=true; document.visibilityState="hidden";
  handlers.visibilitychange(); render(30); render(45); await flush();
  assert.equal(receipts.length,1);
  document.hidden=false; document.visibilityState="visible"; focused=false;
  handlers.visibilitychange(); await flush(); assert.equal(receipts.length,1);
  focused=true; handlers.focus(); handlers.online(); await flush();
  render(60); render(75); await flush();
  assert.deepEqual(receipts.map(r=>r.start_at),[15,45,75]);
  assert(receipts.every(r=>r.page_foreground));
  console.log(JSON.stringify({retry:true, dedup:true, hidden:true, focus_restored:true,
     superseded_skipped:true, attempts, accepted:receipts.length}));
})();
