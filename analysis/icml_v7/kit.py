import random,json,re,zipfile
from pathlib import Path
O=Path(__file__).parent
D=next(Path('results/icml_v6').glob('C053*'))
html=(D/'C053_BLINDED_ANNOTATOR.html').read_text(encoding='utf8')
items=json.loads((D/'C053_BLINDED_ITEMS.json').read_text(encoding='utf8'))
assert len(items)==299
for who in ['A','B']:
    random.Random(810+ord(who)).shuffle(items)
    data=json.dumps([{k:v for k,v in r.items() if k!='student_equals_teacher_top1'} for r in items]).replace('<',r'\u003c')
    page=re.sub(r'const ITEMS = .*?;\n',lambda _:'const ITEMS = '+data+';\n',html,count=1)
    page=page.replace('c053_ratings_v1','c060_independent_'+who).replace('c053_human_ratings','C060_'+who)
    page=page.replace('C053 Blinded Training-Site Annotator','Independent review '+who)
    page=page.replace('!!r.replacement_indeterminate_suffix',"r.replacement_indeterminate_suffix==='yes'").replace('!!r.ambiguous_or_partial_token',"r.ambiguous_or_partial_token==='yes'")
    page=page.replace("    item_id: id,",f"    rater:'{who}', item_id: id,").replace("const cols=['item_id'", "const cols=['rater','item_id'")
    page=page.replace('let idx = 0;',"""let idx = Math.max(0,ITEMS.findIndex(x=>!ratings[x.item_id]?.student_category||!ratings[x.item_id]?.teacher_category));
function validate(){
 saveCur();
 const i=ITEMS.findIndex(x=>!ratings[x.item_id]?.student_category||!ratings[x.item_id]?.teacher_category);
 if(i<0)return true;
 idx=i;render();alert('Please complete both choices for this item before the final export.');return false;
}""")
    page=page.replace('function exportCSV(){','function exportCSV(){ if(!validate())return;').replace("function exportJSON(){ saveCur();","function exportJSON(){ if(!validate())return;")
    page=page.replace('render();\n</script>',"""for(const id of ['scat','tcat','indet','ambig','notes'])document.getElementById(id).addEventListener('input',saveCur);
render();
</script>""")
    page=page.replace('<div class="card">','''<details style="margin-bottom:16px"><summary>How to rate each choice</summary>
<p>Read the problem and prefix. Judge the highlighted student token and the teacher alternative separately. Identical tokens normally warrant identical judgments. A surprising token can be valid. For a partial token or missing context, use the ambiguity option when the meaning is unclear.</p>
<ul><li>New math error means the choice introduces a new mathematical, logical or arithmetic mistake.</li>
<li>Valid alternative or wording includes a defensible different computation.</li>
<li>Notation or formatting covers a purely stylistic change.</li>
<li>Propagated error continues an existing mistake.</li>
<li>Insufficient context covers cases you cannot resolve.</li></ul>
<p>Flag broken suffixes and ambiguous or partial tokens independently. Work alone. Save a backup before switching devices. Export the completed JSON only when all 299 items are rated.</p></details>
<div class="card">''',1)
    page=page.replace('<button onclick="exportCSV()">',"""<button onclick="saveCur();dl('progress.json',JSON.stringify(ratings),'application/json')">Backup</button>
<label>Resume backup <input type="file" accept=".json" onchange="restore(this)"></label>
<button onclick="exportCSV()">""")
    page=page.replace('function exportCSV()',"""async function restore(input){
 const a=JSON.parse(await input.files[0].text());
 if(Array.isArray(a)||!Object.entries(a).every(([k,v])=>v.item_id===k&&v.rater==='ROLE'&&ITEMS.some(q=>q.item_id===k)))return alert('Invalid backup for this rater.');
 if(!confirm('Replace this reviewer’s current progress with the selected backup?'))return;
 localStorage.setItem('c060_independent_ROLE', JSON.stringify(a));location.reload();
}
function exportCSV()""".replace('ROLE',who))
    assert all(k not in page for k in ['Strong8','Random8','sampled_from_arms','!!r.','teacher_prob_student_tok'])
    assert 'function validate()' in page and 'rater:' in page and 'function restore' in page
    (O/f'ICML_Rater_{who}.html').write_text(page,encoding='utf8')
    (O/f'rater{who}.js').write_text(page.split('<script>')[1].split('</script>')[0],encoding='utf8')
