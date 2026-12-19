from docx import Document
from docx.shared import Pt,Inches,RGBColor
from docx.oxml import OxmlElement as el
from docx.oxml.ns import qn
from pathlib import Path
import re
s=Path('analysis/ICML_synthesis.md').read_text(encoding='utf-8-sig').splitlines()
d=Document()
sec=d.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.left_margin=sec.right_margin=sec.top_margin=sec.bottom_margin=Inches(1)
for n,size in [('Normal',12),('Title',19),('Heading 1',16),('Heading 2',14)]:
 st=d.styles[n];st.font.name='Times New Roman';st.font.size=Pt(size);st.font.color.rgb=RGBColor.from_string('000000');st.font.bold=n!='Normal'
 for k in list(st.element.rPr.rFonts.attrib):
  if 'theme' in k.lower():del st.element.rPr.rFonts.attrib[k]
 f=st.paragraph_format;f.space_before=Pt(10 if n=='Heading 2' else 0);f.space_after=Pt(6);f.line_spacing=1.04
p=sec.header.paragraphs[0];z=p.add_run('ICML    /    REASONING DISTILLATION                                      RESEARCH NOTES     •     16 DEC 2026');z.font.size=Pt(9);z.font.color.rgb=RGBColor.from_string('35586A')
p=sec.footer.paragraphs[0];p.alignment=1;field=el('w:fldSimple');field.set(qn('w:instr'),'PAGE');p._p.append(field)
def para(t):
 if type(t)==int:t=s[t]
 p=d.add_paragraph()
 for i,v in enumerate(t.replace(chr(96),'').split('**')):p.add_run(v).bold=bool(i%2)
 return p
def h(t):d.add_heading(t,2)
def page(t):d.add_heading(t,1).paragraph_format.page_break_before=True
def cells(i):return [a.strip() for a in s[i].strip('|').split('|')]
def table(rows,width):
 t=d.add_table(rows=0,cols=len(width));t.autofit=False
 for col,w in zip(t.columns,width):col.width=Inches(w)
 for i,row in enumerate(rows):
  rr=t.add_row()
  if i==0:rr._tr.get_or_add_trPr().append(el('w:tblHeader'))
  for j,(c,val) in enumerate(zip(rr.cells,row)):
   c.width=Inches(width[j]);p=c.paragraphs[0];p.paragraph_format.space_before=Pt(3);p.paragraph_format.space_after=Pt(4);p.paragraph_format.line_spacing=1.0
   r=p.add_run(str(val));r.font.size=Pt(10.5);r.bold=i==0
   if not i:r.font.color.rgb=RGBColor.from_string('FFFFFF')
   sh=el('w:shd');sh.set(qn('w:fill'),'304F62' if not i else ('EAF0F3' if i%2 else 'F7F8F9'));c._tc.get_or_add_tcPr().append(sh)
 d.paragraphs[-1].paragraph_format.keep_with_next=True
def hist(i):
 a,b,c=cells(i);para('**'+a+'.** '+b+' '+c)
d.add_heading('How supervision placement shapes reasoning',0)
para('**Research question.** How should a student spend a limited number of training labels so that it learns to correct a mistake and can still finish the solution?')
h('The central result')
para('On Qwen3-0.6B, reserving 16 of 64 labels for tokens the teacher already considered likely raised GSM8K accuracy by **2.60 percentage points across three seeds**. The new selection retained every strongly disputed token in the baseline mask. The longest unlabeled stretch fell from 30.8 to 13.6 tokens on average.')
para('A larger student complicates the picture. Reserving 32 labels reduced the longest gap to about seven tokens in both Qwen models. Accuracy rose on the smaller student and fell on the larger one in seed 0. The next study should isolate spacing from the value of the tokens it replaces.')
h('From finding a mistake to finishing the solution')
hist(10)
para('The teacher strongly disagreed at 5.7% of generated positions. In the original analysis the teacher’s preferred token was among the student’s top three choices about 82% of the time. Candidate availability alone cannot tell us whether the student will choose it or follow through.')
hist(11)
h('How to read this report')
para('Pages 2–6 trace the evidence and reanalysis. Pages 7–8 propose a selection method and tests for an ICML submission. The historical results come from project records. The new calculations use archived predictions and reconstructed masks. No new models were trained for this report.')
page('1. Learning a correction and executing it')
para('A fork is a position where the teacher would change the student’s continuation. A local repair measures whether a trained student chooses the corrective token when shown that prefix. End-to-end accuracy requires the student to generate the rest of the solution.')
h('What happens after a verified correct step?')
table([['Seed','Accuracy advantage after the supplied step'],['0','+13.09 percentage points'],['1','+11.75 percentage points'],['2','+14.48 percentage points']],[1,5.5])
para('E14 and E19 compared proportional allocation with extreme sparse selection under shared prefixes. Providing the correct step removes the immediate choice. The remaining differences show that the students also differed in their ability to continue.')
h('Controls that changed the interpretation')
hist(12)
para('**E5, E8 and E10.** Across three seeds, the sparse model achieved 54.51% GSM8K accuracy, proportional allocation 71.72% and fixed 64 labels 70.58%. The 17.21-point gap against sparse selection was substantial. The proportional advantage over fixed allocation was only 1.14 points [−0.23, +2.58]. Sparse selection also struggled across transfer benchmarks.')
hist(14)
h('Inference efficiency is a separate result')
para('**E6, E7, E18, E26 and C005.** Certified stopping reproduced all 1,857 E7 decisions with 22–30% fewer tokens. Latency remains unmeasured. RankMix and top-two verification showed no clear gain. Longer decodes changed finished answers, and missing token IDs precluded exact replay.')
page('2. What changed inside the supervision masks?')
para('Each mask selects 64 labels in a 256-token window. For the observed student token, teacher probability below 0.1 means strong disagreement, 0.1 to below 0.5 means moderate disagreement and 0.5 or more means alignment. Surprise alone does not prove an error.')
table([['Reserved slots','Aligned share','Strong','Moderate','Max gap','GSM8K','Repairs / losses']]+[cells(i) for i in range(24,31)],[.78,.79,.66,.85,.74,.76,1.92])
para('Qwen3-0.6B, seed 0. Max gap is the mean longest unlabeled stretch, including edges. Losses count previously correct answers that became wrong.')
h('Hypothesis 1. Spacing matters even with corrections fixed')
para(32)
para('At 16 reserved slots, the longest gap shrank by 56% while the aligned share grew by only 4.62 percentage points. A controlled test should move aligned positions while keeping all other selected positions fixed.')
h('Hypothesis 2. Too little corrective information hurts repair')
para(34)
para('The upper curve has only one seed. The optimum remains uncertain.')
page('3. Stable gains across seeds, different beneficiaries')
para('E20 compared each question under matched training seeds. The table gives mean changes in percentage points and 95% question-bootstrap intervals. Each row compares a higher reservation with a lower one.')
table([['Reserved slots','GSM8K  •  1,319 questions','MATH L1–3  •  238 questions']]+[cells(i) for i in range(40,43)],[1.45,2.45,2.6])
h('Did the intervention mainly prevent regressions?')
para(44)
h('Hypothesis 3. Execution improves across a population')
table([['16 reserved slots versus zero','Observed count'],['Net additional correct answers in seeds 0, 1 and 2','36, 33 and 34'],['Questions improved in at least one seed','258'],['Questions harmed in at least one seed','192'],['Questions showing both a win and a loss','56'],['Questions improved in every seed','6']],[4.65,1.85])
para(46)
para('**Implication for E23.** Select examples using repeated predictions on training data. Compare persistent failures with examples selected from one draw. Keep all evaluation outcomes outside the mining procedure.')
page('4. Why did the larger Qwen model reverse?')
para(50)
table([['Student','Strong labels','Aligned share','Max gap','Δ repairs','Δ losses']]+[cells(i) for i in range(54,57)],[1.25,1.13,1.18,1.04,.94,.96])
para('Seed 0, GSM8K. Qwen3-0.6B gained 48 correct answers. Qwen3-1.7B lost 29 and Llama gained 27. Positive changes in losses indicate additional regressions.')
h('Hypothesis 4. Moderate disagreements have different value')
para('At 32 reserved slots, the larger Qwen retained every strong disagreement, while the mean number of moderate labels fell from 22.03 to 16.73. The smaller Qwen went from 22.67 to 11.15. The larger student may rely more on refinements at moderately disputed positions. The present data cannot isolate their value.')
para(58)
h('Limits of the generalization evidence')
para(60)
para('The 1.7B result fell from 86.58% to 84.38% on GSM8K. Both trained variants still exceeded the 82.26% base. The decline is relative to the zero-reservation strategy.')
page('5. What do the gradient measurements establish?')
h('Selection and target source')
para(64)
h('Hypothesis 5. Training changes the cost of correction')
para(66)
table([['Training step','Zero reserved slots','32 reserved slots'],['0','0.002','0.002'],['10','0.290','0.263'],['50','0.445','0.276'],['150','0.348','0.185'],['167','0.347','0.185']],[1.5,2.5,2.5])
para(68)
para('The last checkpoint shows a 47% reduction in this diagnostic. To test the timing hypothesis, compare early, late and uniformly distributed reservations while matching the total number of corrective and aligned labels.')
page('6. A proposed selection method')
para('**Correction-constrained coverage distillation** is a working name for a method that preserves informative corrections and distributes the remaining supervision over the solution. Its value depends on whether the spacing experiment succeeds.')
h('Objective under a fixed budget')
para('Let S be the selected positions in a trajectory of length L, B the label budget and uᵢ the estimated learning value at position i. Define the distance from token t to its nearest selected position and the mean distance over the trajectory.')
def eq(t):
 p=d.add_paragraph();p.alignment=1
 m=el('m:oMath');r=el('m:r');v=el('m:t');v.text=t;r.append(v);m.append(r);p._p.append(m)
eq('d(t, S) = min { |t − s| ∶ s ∈ S }')
eq('D(S) = (1/L) ∑(t = 1 … L) d(t, S)')
eq('S* = arg max { ∑(i ∈ S) uᵢ − λ D(S) ∶ |S| = B, C ⊆ S }')
para('C is a mandatory core of corrections with at most B positions. The nonnegative weight λ sets the importance of spacing. The objective uses mean distance. Report the maximum gap separately because the two statistics can rank masks differently.')
h('A first implementation')
para('**1. Select the core.** Use teacher surprise and student support to identify potentially useful corrections. In the first controlled test, reuse the 16-slot policy’s non-aligned positions exactly.')
para('**2. Fill remaining slots.** At each step select the still-eligible token with the largest combined utility and reduction in mean distance. Use deterministic tie-breaking. This greedy implementation is a heuristic.')
para('**3. Calibrate on development data.** Compare against evenly spaced, random and highest-surprise masks under equal budgets. Track token scoring cost, selection time and training compute. Drop the spacing term if it adds no reproducible value.')
h('Potential paper title')
para('Learning to Correct, Forgetting to Execute: How Supervision Placement Shapes Reasoning Distillation').runs[0].italic=True
page('7. Experiment priorities and publication criteria')
para('The first priority is to test the mechanism and repeat the model reversal. The 78% GSM8K target remains an engineering goal. The paper’s main claim should depend on controlled evidence.')
para(72)
para(73)
para(74)
para('4. **Selection baselines.** Compare the proposed method with the fixed policies, random selection and a development-selected configuration. Account for scoring costs.')
para(76)
h('What would justify the contribution?')
para('A strong result would show that rearranging comparable labels changes downstream execution after the strongest corrections are fixed. A null geometry result would redirect the study toward the value of displaced labels, optimization and task transfer.')
page('8. Prior work and reproducibility')
h('What distinguishes this project')
for title,aid,desc in [('Not All Disagreement Is Learnable','2605.26844','Uses student support to distinguish learnable disagreements. Compare to support-aware scoring on the same archived rollouts.'),('DIAL-OPD','2610.11659','Accounts for probability scale when ranking disagreements. Compare its selection criterion under a matched budget.'),('Extremely Sparse Supervision Incentivizes Reasoning Ability','2609.04565','Reports success with very few tokens. Investigate how rollout refresh, loss and token selection affect the apparent contrast with E5.')]:
 p=para('**'+title+'.** '+desc+' ')
 from docx.opc.constants import RELATIONSHIP_TYPE as RT
 link=el('w:hyperlink');link.set(qn('r:id'),p.part.relate_to('https://arxiv.org/abs/'+aid,RT.HYPERLINK,is_external=True))
 r=p.add_run('arXiv '+aid);r.underline=True;r.font.color.rgb=RGBColor.from_string('24536C');link.append(r._r);p._p.append(link)
para('These papers use different training settings. The proposed contribution concerns the downstream effect of moving supervision while preserving the strongest corrections. This targeted comparison does not establish priority.')
h('Reproducing the analysis')
para(84)
para(86)
para('**Project files.** ICML_reanalysis.zip contains the analysis script and its console output. ICML_synthesis.md contains the original research notes. Both remain separate from this document.')
d.core_properties.title='How supervision placement shapes reasoning'
d.save('analysis/ICML_Research_Synthesis.docx')

