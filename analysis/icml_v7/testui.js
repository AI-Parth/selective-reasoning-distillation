const fs=require('fs'), vm=require('vm'),assert=require('assert')
function run(who){
 const ui={},state={},tasks=[];
 const ctx={document:{getElementById(id){return ui[id]??={value:'',addEventListener(){}}}},
 localStorage:{getItem(k){return state[k]},setItem(k,v){state[k]=v}},alert(x){tasks.push(x)}};
 vm.createContext(ctx);
 vm.runInContext(fs.readFileSync('analysis/icml_v7/rater'+who+'.js','utf8'),ctx);
 const r=s=>vm.runInContext(s,ctx)
 assert.equal(r("ITEMS.length"),299);
 assert.equal(r("validate()"),false);
 r("document.getElementById('indet').checked=false;document.getElementById('ambig').checked=true;saveAndMove(1);saveAndMove(-1)");
 assert.strictEqual(ui.indet.checked,false);assert.strictEqual(ui.ambig.checked,true)
 assert.equal(r('ratings[ITEMS[0].item_id].rater'),who);
 assert.equal(Object.keys(state)[0],'c060_independent_'+who);
 const ids=r('ITEMS.map(i=>i.item_id)');
 assert.equal(new Set(ids).size,299)
 return ids
}
let a=run('A'),b=run('B')
assert(a.some((v,i)=>v!==b[i])&&a.every(i=>b.includes(i)))
console.log('Reviewer forms load all unique IDs, vary order, preserve checkbox values, block incomplete final exports and use distinct local keys.')
