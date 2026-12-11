#!/usr/bin/env python3
"""Original vector illustrations for the research notebook; no remote assets."""
from pathlib import Path
from html import escape

ROOT=Path(__file__).resolve().parents[1]/'blog'/'assets'/'covers'
ROOT.mkdir(parents=True,exist_ok=True)
INK='#29362d'; MUTED='#74816f'; GREEN='#4c6b51'; ORANGE='#b45d3e'; PAPER='#f1f2e9'; LINE='#cbd1c1'
generated = []

def text(x,y,value,size=12,color=MUTED,**attrs):
    more=' '.join(f'{k.replace("_","-")}="{v}"' for k,v in attrs.items())
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" {more}>{escape(value)}</text>'

def rect(x,y,w,h,color=PAPER,stroke=LINE,rx=5):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{color}" stroke="{stroke}"/>'

def line(x1,y1,x2,y2,color=LINE,dash=False,arrow=False):
    return f'<path d="M{x1} {y1} L{x2} {y2}" fill="none" stroke="{color}" stroke-width="1.5"'+(' stroke-dasharray="5 5"' if dash else '')+(' marker-end="url(#arrow)"' if arrow else '')+'/>'

def base(slug,title,number,kicker,body):
    dots=''.join(f'<circle cx="{x}" cy="{y}" r=".7" fill="#cbd2c1"/>' for x in range(30,800,25) for y in range(60,390,25))
    svg=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 420" role="img" aria-labelledby="title desc"><title id="title">{escape(title)}</title><desc id="desc">{escape(kicker)}. Conceptual diagram; no measured data.</desc><defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="5" refY="3" orient="auto"><path d="M0 0 L6 3 L0 6" fill="none" stroke="{MUTED}" stroke-width="1.2"/></marker></defs><rect width="800" height="420" fill="{PAPER}"/>{dots}<g font-family="Arial, Helvetica, sans-serif">{text(765,35,kicker,10,MUTED,text_anchor='end',letter_spacing='1.6')}{body}{line(35,377,765,377)}</g></svg>'''
    (ROOT/(slug+'.svg')).write_text(svg)
    generated.append(slug)

body=''
for x,y,w,h,label,sub in [(67,150,170,100,'POLICY','choose an action'),(315,150,170,100,'ENVIRONMENT','return an observation'),(563,150,170,100,'VERIFIER','check the outcome')]:
    body+=rect(x,y,w,h,'#f8f8f1')+text(x+w/2,y+43,label,14,INK,text_anchor='middle',letter_spacing='1')+text(x+w/2,y+67,sub,11,MUTED,text_anchor='middle')
body+=line(241,200,307,200,MUTED,arrow=True)+line(490,200,555,200,MUTED,arrow=True)
body+='<path d="M648 258 V315 H152 V259" fill="none" stroke="#b45d3e" stroke-width="2" marker-end="url(#arrow)"/>'
body+=text(400,337,'verified outcomes → policy updates',12,ORANGE,text_anchor='middle')
body+=text(400,105,'ACTION → FEEDBACK → LEARNING',13,GREEN,text_anchor='middle',letter_spacing='3')
base('agentic-rl','Agentic RL: the policy, environment, verifier and learning loop',1,'LEARNING SIGNAL',body)

body=text(56,115,'DRAFT',10,MUTED,letter_spacing='2')+text(56,199,'VERIFY',10,MUTED,letter_spacing='2')+text(56,298,'COMMIT',10,MUTED,letter_spacing='2')
for i in range(8):
    x=177+i*65
    body+=rect(x,85,48,43,'#e1e7d9')+text(x+24,112,f't{i+1}',13,GREEN,text_anchor='middle')
    body+=line(x+24,135,x+24,168,MUTED,arrow=True)
body+=rect(160,173,549,62,'#f8f8f1')+text(435,209,'ONE TARGET PASS',14,INK,text_anchor='middle',letter_spacing='2')
for i in range(5):
    x=177+i*65
    body+=line(x+24,241,x+24,261,MUTED,arrow=True)+rect(x,268,48,43,GREEN,GREEN)+text(x+24,296,f't{i+1}',13,'#f8f7f3',text_anchor='middle')
body+=rect(502,268,48,43,'#efddcc','#c89a7e')+text(526,296,'t*',13,ORANGE,text_anchor='middle')+text(602,296,'re-sample',11,ORANGE)
body+=text(400,352,'cheap proposals · exact correction · hardware-dependent gains',12,MUTED,text_anchor='middle')
base('speculative-decoding','Speculative decoding: draft, parallel verification, and accepted tokens',2,'INFERENCE ECONOMICS',body)

body=text(70,107,'SERIAL DEPTH',11,MUTED,letter_spacing='2')+text(70,245,'PARALLEL WIDTH',11,MUTED,letter_spacing='2')
for i in range(5):
    x=83+i*128
    body+=rect(x,131,87,50,'#f8f8f1')+text(x+44,161,['draft','inspect','revise','test','answer'][i],12,INK,text_anchor='middle')
    if i<4:body+=line(x+91,156,x+120,156,MUTED,arrow=True)
for i in range(4):
    x=93+i*100
    body+=rect(x,266,72,42,'#e3e8db')+text(x+36,292,f'path {i+1}',11,GREEN,text_anchor='middle')+line(x+72,287,569,287,LINE,dash=True)
body+=rect(570,258,132,59,GREEN,GREEN)+text(636,292,'SELECT',13,'#f8f7f3',text_anchor='middle',letter_spacing='2')
body+=text(400,352,'compare marginal quality gain per unit of compute',12,ORANGE,text_anchor='middle')
base('test-time-compute','Test-time compute: serial revision, parallel candidates and selection',3,'COMPUTE ALLOCATION',body)

body=''
for i,(label,col) in enumerate([('TEXT','#d6e2cd'),('VISION','#eedbcc'),('AUDIO','#d9dfe6')]):
    x=112+i*225
    body+=rect(x,88,130,47,col,LINE)+text(x+65,117,label,12,INK,text_anchor='middle',letter_spacing='2')+line(x+65,140,x+65,185,MUTED,arrow=True)
body+=rect(92,192,616,77,'#f8f8f1')+text(400,237,'SHARED MULTIMODAL BACKBONE',17,INK,text_anchor='middle',letter_spacing='1')
for i,(label,col) in enumerate([('representation',GREEN),('objective',ORANGE),('routing',MUTED)]):
    x=177+i*225
    body+=line(x,275,x,300,MUTED,arrow=True)+text(x,325,label,13,col,text_anchor='middle')
base('native-multimodal','Native multimodality: representation, objectives and routing in a shared model',4,'SHARING & SPECIALIZATION',body)

body=text(64,91,'THE CONTEXT WINDOW',10,MUTED,letter_spacing='2')+rect(61,107,430,193,'#f8f8f1')
for j in range(6):
    for i in range(12):
        col=GREEN if (j,i) in [(1,4),(2,8),(4,2),(4,3)] else '#e0e4d8'
        body+=rect(80+i*32,126+j*25,23,12,col,col,2)
body+=rect(550,120,187,72,'#e1e8d9')+text(643,149,'WORKING STATE',12,INK,text_anchor='middle',letter_spacing='1')+text(643,174,'current facts and constraints',12,GREEN,text_anchor='middle')
body+=rect(550,230,187,72,'#ece1d4')+text(643,259,'EXTERNAL MEMORY',12,INK,text_anchor='middle',letter_spacing='1')+text(643,283,'source · version · retrieval',10,ORANGE,text_anchor='middle')
body+=line(499,158,541,158,MUTED,arrow=True)+line(643,197,643,221,MUTED,arrow=True)
body+=text(280,328,'capacity ≠ recall ≠ correct use',13,ORANGE,text_anchor='middle')
base('context-and-memory','Context and memory: context capacity, working state and versioned external memory',5,'STATE & RETRIEVAL',body)

body=text(400,92,'MODEL RESOURCE BUDGETS',14,GREEN,text_anchor='middle',letter_spacing='2')
for x,y,label,sub,col in [(85,123,'RESIDENT WEIGHTS','total capacity',GREEN),(430,123,'ACTIVE COMPUTE','work for this token',ORANGE),(85,241,'PERSISTENT STATE','history × concurrency',ORANGE),(430,241,'COMMUNICATION','dispatch · move · synchronize',GREEN)]:
    body+=rect(x,y,285,82,'#f8f8f1')+rect(x,y,5,82,col,col,0)+text(x+23,y+34,label,12,INK,letter_spacing='1')+text(x+23,y+59,sub,12,MUTED)
body+=line(379,164,421,164,MUTED,arrow=True)+line(379,282,421,282,MUTED,arrow=True)
base('model-architecture','Architecture: resident weights, active computation, persistent state and communication',6,'ARCHITECTURE & COST',body)

body=''
for x,y,label in [(225,131,'ROCK'),(575,131,'PAPER'),(400,298,'SCISSORS')]:
    body+=f'<circle cx="{x}" cy="{y}" r="43" fill="#f8f8f1" stroke="{LINE}"/>'+text(x,y+4,label,12,INK,text_anchor='middle',letter_spacing='1')
body+=line(276,131,523,131,MUTED,arrow=True)+line(548,172,440,268,MUTED,arrow=True)+line(361,268,254,174,MUTED,arrow=True)
body+=rect(318,189,164,50,'#e1e8d9')+text(400,220,'POPULATION',12,GREEN,text_anchor='middle',letter_spacing='1')
body+=text(400,88,'NON-TRANSITIVE PAYOFFS',12,ORANGE,text_anchor='middle',letter_spacing='2')+text(400,359,'training depends on the opponent distribution',12,MUTED,text_anchor='middle')
base('games-and-self-play','Self-play: a cycle of best responses and an opponent population',7,'OPPONENTS & CURRICULA',body)

body=rect(75,184,150,76,'#f8f8f1')+text(150,218,'CONTENT',13,INK,text_anchor='middle',letter_spacing='1')+text(150,242,'facts to inspect',11,MUTED,text_anchor='middle')
body+=rect(326,184,148,76,'#e1e8d9')+text(400,226,'AGENT',14,GREEN,text_anchor='middle',letter_spacing='1')+rect(586,184,146,76,'#f8f8f1')+text(659,226,'TOOL',14,INK,text_anchor='middle',letter_spacing='1')
body+=line(233,222,316,222,MUTED,arrow=True)+line(482,222,576,222,MUTED,arrow=True)+line(543,158,543,300,ORANGE,dash=True)
body+=rect(413,84,260,48,'#ece1d4')+text(543,113,'AUTHORIZATION RECORD',12,ORANGE,text_anchor='middle',letter_spacing='1')+line(543,138,543,174,ORANGE,arrow=True)
body+=text(400,339,'authorize each tool action against its scope',13,MUTED,text_anchor='middle')
base('agent-security','Agent security: data informs reasoning while authorization controls execution',8,'AUTHORITY & BOUNDARIES',body)

body=text(400,95,'STATE REQUIRED FOR RECOVERY',12,GREEN,text_anchor='middle',letter_spacing='1.5')
for i,(label,sub) in enumerate([('CONTRACT','required outcome'),('ARTIFACT','current version'),('EVIDENCE','checks that apply'),('CHECKPOINT','resume here')]):
    x=60+i*175
    body+=rect(x,152,145,80,'#f8f8f1')+text(x+72.5,185,label,11,INK,text_anchor='middle',letter_spacing='.8')+text(x+72.5,210,sub,10,MUTED,text_anchor='middle')
    if i<3:body+=line(x+150,192,x+166,192,MUTED,arrow=True)
body+='<path d="M657 241 V302 H132 V242" fill="none" stroke="#b45d3e" stroke-width="1.5" marker-end="url(#arrow)"/>'
body+=text(400,337,'resume from versioned artifacts and checks',13,ORANGE,text_anchor='middle')
base('agent-harness','Agent harness: task contract, versioned artifact, evidence and a recoverable checkpoint',9,'STATE & RECOVERY',body)

body=text(162,100,'CANDIDATES',11,MUTED,text_anchor='middle',letter_spacing='1.5')
for j in range(4):
    for i in range(5):
        x=77+i*35;y=131+j*35
        col=ORANGE if (j,i) in [(1,2),(3,4)] else GREEN
        body+=rect(x,y,25,25,'#f8f8f1',LINE,3)+f'<circle cx="{x+12.5}" cy="{y+12.5}" r="4" fill="{col}"/>'
body+=line(260,199,335,199,MUTED,arrow=True)+rect(345,163,144,72,'#e1e8d9')+text(417,207,'JUDGE',14,GREEN,text_anchor='middle',letter_spacing='1')
body+=line(497,199,570,199,MUTED,arrow=True)+rect(581,162,146,73,'#f8f8f1')+text(654,206,'SCORE',14,GREEN,text_anchor='middle',letter_spacing='1')
body+='<path d="M165 283 V315 H571" fill="none" stroke="#b45d3e" stroke-width="1.5" stroke-dasharray="5 5" marker-end="url(#arrow)"/>'
body+=rect(581,285,146,59,'#ece1d4')+text(654,320,'OUTCOME',12,ORANGE,text_anchor='middle',letter_spacing='1')+text(374,298,'independent check',11,ORANGE,text_anchor='middle')
base('evaluation-and-reward','Evaluation: candidate search, a proxy score and an independently checked outcome',10,'SCORES & OBJECTIVES',body)

body=text(400,91,'ONE CORE. SEVERAL EXECUTIONS.',14,GREEN,text_anchor='middle',letter_spacing='1.6')
for i,(label,col) in enumerate([('PRELUDE',MUTED),('SHARED CORE',GREEN),('CODA',MUTED)]):
    x=77+i*245
    body+=rect(x,151,160,71,'#f8f8f1')+text(x+80,193,label,12,col,text_anchor='middle',letter_spacing='1')
    if i<2:body+=line(x+168,187,x+233,187,MUTED,arrow=True)
body+='<path d="M471 235 V278 H322 V235" fill="none" stroke="#b45d3e" stroke-width="2" marker-end="url(#arrow)"/>'
body+=text(400,304,'repeat computation',12,ORANGE,text_anchor='middle')
body+=text(400,351,'unique weights ≠ executed work ≠ cached state',13,MUTED,text_anchor='middle')
base('looped-transformers','Looped Transformers: shared weights, repeated execution, separate state costs',11,'RECURRENT DEPTH',body)

body=rect(54,136,166,103,'#f8f8f1')+text(137,177,'TARGET',13,INK,text_anchor='middle',letter_spacing='1')+text(137,203,'hidden features',11,MUTED,text_anchor='middle')
body+=line(229,187,277,187,MUTED,arrow=True)
for i in range(4):
    x=291+i*65
    body+=rect(x,146,48,81,'#e1e8d9')+text(x+24,193,f't{i+1}',13,GREEN,text_anchor='middle')
body+=text(411,123,'PARALLEL DRAFT',11,GREEN,text_anchor='middle',letter_spacing='1')+line(555,187,591,187,MUTED,arrow=True)
body+=rect(606,151,141,72,'#f8f8f1')+text(676,194,'VERIFY',13,INK,text_anchor='middle',letter_spacing='1')
body+=line(400,247,400,285,MUTED,arrow=True)+text(400,315,'ROUND TIME / COMMITTED TOKENS',14,ORANGE,text_anchor='middle',letter_spacing='1')
body+=text(400,350,'throughput = committed tokens / round time',12,MUTED,text_anchor='middle')
base('dflash','DFlash: parallel proposals and verification, measured by time per committed token',12,'PARALLEL DRAFTING',body)

body=text(400,88,'FROM MOTION TO INTERACTION',14,GREEN,text_anchor='middle',letter_spacing='1.6')
for x,label in [(85,'MOTION DATA'),(450,'SHARED DYNAMICS')]:
    body+=rect(x,112,265,56,'#f8f8f1')+text(x+132,146,label,12,INK,text_anchor='middle',letter_spacing='1')+line(x+132,176,400,212,MUTED,arrow=True)
body+=rect(278,220,244,57,'#e1e8d9')+text(400,254,'BODY CONTROLLER',13,GREEN,text_anchor='middle',letter_spacing='1')
body+=text(157,254,'TASK GOAL',11,ORANGE,text_anchor='middle')+line(214,248,268,248,MUTED,arrow=True)+line(533,248,585,248,MUTED,arrow=True)+text(661,254,'CONTACT',12,ORANGE,text_anchor='middle')
body+='<path d="M660 274 V317 H400 V285" fill="none" stroke="#b45d3e" stroke-width="1.5" marker-end="url(#arrow)"/>'
body+=text(400,353,'contact feedback updates the control state',12,MUTED,text_anchor='middle')
base('whole-body-control','Whole-body control: motion priors, shared dynamics, task goals and contact feedback',13,'MOTION & CONTACT',body)

body=text(400,106,'SIMULATION EXECUTION PATH',13,GREEN,text_anchor='middle',letter_spacing='1.5')
for i,(label,sub) in enumerate([('CONFIGURATION','intended values'),('RUNTIME','loaded values'),('TRAJECTORY','applied actions'),('SCORE','task evidence')]):
    x=54+i*179
    body+=rect(x,169,153,93,'#f8f8f1')+text(x+76.5,208,label,11,INK,text_anchor='middle',letter_spacing='.5')+text(x+76.5,235,sub,11,MUTED,text_anchor='middle')
    if i<3:body+=line(x+157,215,x+172,215,MUTED,arrow=True)
body+=line(130,276,130,303,ORANGE)+line(667,276,667,303,ORANGE)+line(130,303,667,303,ORANGE)
body+=text(400,338,'check parameter delivery, dynamics, and scoring',12,ORANGE,text_anchor='middle')
base('simulation-reality','Simulation: configured values, runtime state, executed trajectory and task score',14,'SIMULATION AUDIT',body)

body=''
for i,(label,sub) in enumerate([('EXPECTATION','what should happen'),('OUTPUT','a candidate answer'),('EVIDENCE','what was checked'),('DECISION','what to do next')]):
    x=56+i*179
    body+=rect(x,143,151,87,'#f8f8f1')+text(x+75.5,180,label,11,INK,text_anchor='middle',letter_spacing='1')+text(x+75.5,207,sub,10,MUTED,text_anchor='middle')
    if i<3:body+=line(x+156,186,x+171,186,MUTED,arrow=True)
body+='<path d="M666 243 V298 H131 V242" fill="none" stroke="#b45d3e" stroke-width="1.5" marker-end="url(#arrow)"/>'
body+=text(400,103,'DECISION AND VERIFICATION',13,GREEN,text_anchor='middle',letter_spacing='1.5')+text(400,331,'evaluate retention and transfer separately',13,ORANGE,text_anchor='middle')
base('critical-thinking-agents','Critical thinking with agents: expectations, output, evidence, decisions and retained understanding',15,'JUDGMENT & LEARNING',body)
body=text(400,85,'REASONING STATE TRANSITIONS',14,GREEN,text_anchor='middle',letter_spacing='1.4')
for row,(label,steps) in enumerate([
    ('DISCRETE',('state','token ID','embedding')),
    ('CONTINUOUS',('state','feedback','next state')),
    ('RECURRENT',('state','shared core','refined state')),
]):
    y=115+row*75
    body+=text(62,y+28,label,10,MUTED,letter_spacing='.6')
    for i,step in enumerate(steps):
        x=200+i*180
        body+=rect(x,y,142,47,'#f8f8f1' if i!=1 else '#e1e8d9')+text(x+71,y+28,step,12,INK,text_anchor='middle')
        if i<2:body+=line(x+148,y+23,x+171,y+23,MUTED,arrow=True)
body+=text(400,350,'representation · serial work · stopping policy',12,ORANGE,text_anchor='middle')
base('latent-reasoning','Latent reasoning: discrete tokens, continuous feedback, and recurrent depth',16,'REASONING INTERFACES',body)

body=text(184,78,'SELECTED INTERACTIONS',11,GREEN,text_anchor='middle',letter_spacing='1')
for row in range(8):
    for col in range(8):
        selected=col<=row and (col==0 or col==2 or col>=row-1)
        body+=rect(73+col*28,99+row*28,22,22,GREEN if selected else '#e5e7df',LINE,rx=2)
body+=line(314,211,414,211,MUTED,arrow=True)
for y,label,sub in [(111,'SELECTION','find useful history'),(188,'STATE','retain what comes next'),(265,'MOVEMENT','bring data to execution')]:
    body+=rect(438,y,300,60,'#f8f8f1')+text(458,y+25,label,11,GREEN,letter_spacing='1')+text(458,y+44,sub,11,MUTED)
body+=text(400,354,'measure selection, memory traffic, and kernel time',12,ORANGE,text_anchor='middle')
base('sparse-attention-cost','Sparse attention: selected interactions and the costs of selection, state, and movement',17,'ATTENTION & COST',body)

body=text(400,85,'256 GPUS / ONE RESOURCE POOL',14,GREEN,text_anchor='middle',letter_spacing='1.4')
for i in range(32):
    col=ORANGE if i<9 else MUTED if i==9 else GREEN
    x=58+(i%8)*43;y=127+(i//8)*46
    body+=rect(x,y,32,32,col,col,rx=3)+text(x+16,y+21,'8',12,'#fff',text_anchor='middle')
body+=text(225,329,'one block = eight GPUs',11,MUTED,text_anchor='middle')
for y,label,col in [(126,'72 / SERVING',ORANGE),(195,'8 / PLATFORM RESERVE',MUTED),(264,'176 / TRAINING',GREEN)]:
    body+=rect(445,y,294,48,'#f8f8f1')+text(467,y+29,label,13,col,letter_spacing='.6')
body+=text(400,357,'then intersect the compute and memory constraints',12,ORANGE,text_anchor='middle')
base('gpu-budget','GPU budgeting: an assumed fleet allocation followed by compute and memory constraints',18,'SERVING & TRAINING',body)

body=text(400,77,'WEIGHTS & ADMISSION',11,ORANGE,text_anchor='middle',letter_spacing='1.4')
body+='<path d="M646 131 V94 H155 V131" fill="none" stroke="#b45d3e" stroke-width="1.5" marker-end="url(#arrow)"/>'
for x,label,sub in [(64,'ROLLOUT','sample actions'),(310,'GROUP QUEUE','tokens · masks · versions'),(556,'LEARNER','update policy')]:
    body+=rect(x,143,180,97,'#f8f8f1')+text(x+90,182,label,13,INK,text_anchor='middle',letter_spacing='.7')+text(x+90,210,sub,10,MUTED,text_anchor='middle')
body+=line(250,190,300,190,MUTED,arrow=True)+line(497,190,546,190,MUTED,arrow=True)
body+=line(400,247,400,277,MUTED,arrow=True)
body+='<path d="M646 247 V310 H574" fill="none" stroke="#74816f" stroke-width="1.5" marker-end="url(#arrow)"/>'
body+=rect(235,285,330,51,'#e1e8d9')+text(400,307,'DURABLE CHECKPOINT',11,GREEN,text_anchor='middle',letter_spacing='1')+text(400,325,'model · optimizer · replay',10,MUTED,text_anchor='middle')
body+=text(400,360,'useful groups · policy lag · recovery work',12,ORANGE,text_anchor='middle')
base('slime-verl','slime and verl: versioned trajectory groups, weight publication, and a durable learning boundary',19,'POLICIES & PIPELINES',body)

body=text(400,85,'CAUSAL ENCODER–DECODER WITH SHARED KV',13,GREEN,text_anchor='middle',letter_spacing='1.4')
for x,label,sub in [(55,'CAUSAL ENCODER','20 layers · full prompt'),(531,'DECODER','20 layers · prompt suffix')]:
    body+=rect(x,122,214,123,'#f8f8f1')+text(x+107,159,label,13,INK,text_anchor='middle',letter_spacing='.5')+text(x+107,190,sub,11,MUTED,text_anchor='middle')
    body+=line(x+107,251,x+107,269,MUTED,arrow=True)+rect(x,279,214,42,'#ece1d4')+text(x+107,305,'SWA / PER-LAYER STATE',11,ORANGE,text_anchor='middle')
body+=rect(294,145,212,83,'#e1e8d9')+text(400,177,'GLOBAL KV',14,GREEN,text_anchor='middle',letter_spacing='1')+text(400,203,'4 producers · layer reuse',11,MUTED,text_anchor='middle')
body+=line(275,184,286,184,MUTED,arrow=True)+line(512,184,524,184,MUTED,arrow=True)
body+=text(400,265,'CSA2',13,GREEN,text_anchor='middle',letter_spacing='2')
body+=text(400,351,'decode still traverses both halves',12,ORANGE,text_anchor='middle')
base('deepseek-v41-infra','DeepSeek V4.1 Flash: causal encoder, shared global KV and a decoder with local state',20,'CED & CSA2',body)

print(f'Generated {len(generated)} original SVG covers.')

# Publish a complete Chinese edition of each original diagram as well.
# Element text (including SVG accessibility text) is translated; geometry is shared.
import xml.etree.ElementTree as ET
ET.register_namespace('', 'http://www.w3.org/2000/svg')
translations = {
 'CAUSAL ENCODER–DECODER WITH SHARED KV':'因果 ENCODER–DECODER 与共享 KV',
 'CAUSAL ENCODER':'因果 ENCODER', 'DECODER':'DECODER',
 '20 layers · full prompt':'20 层 · 完整 PROMPT', '20 layers · prompt suffix':'20 层 · PROMPT 尾部',
 'GLOBAL KV':'GLOBAL KV', '4 producers · layer reuse':'4 个来源层 · 跨层复用',
 'SWA / PER-LAYER STATE':'SWA / 每层独立状态', 'CSA2':'CSA2', 'CED & CSA2':'CED 与 CSA2',
 'decode still traverses both halves':'DECODE 仍然经过前后两部分',
 'DeepSeek V4.1 Flash: causal encoder, shared global KV and a decoder with local state':'DeepSeek V4.1 Flash：因果 encoder、共享 global KV 与维护局部状态的 decoder',
 'WEIGHTS & ADMISSION':'权重与任务准入', 'ROLLOUT':'ROLLOUT', 'sample actions':'采样动作',
 'GROUP QUEUE':'GROUP 队列', 'tokens · masks · versions':'token · mask · 版本',
 'LEARNER':'LEARNER', 'update policy':'更新策略', 'DURABLE CHECKPOINT':'持久 CHECKPOINT',
 'model · optimizer · replay':'模型 · 优化器 · 重放',
 'useful groups · policy lag · recovery work':'有效 group · 策略滞后 · 恢复工作量',
 'POLICIES & PIPELINES':'策略与流水线',
 'slime and verl: versioned trajectory groups, weight publication, and a durable learning boundary':'slime 与 verl：带版本的轨迹组、权重发布与持久学习边界',
 'REASONING STATE TRANSITIONS':'推理状态的迁移',
 'DISCRETE':'离散', 'CONTINUOUS':'连续', 'RECURRENT':'循环',
 'state':'状态', 'token ID':'TOKEN ID', 'embedding':'EMBEDDING',
 'feedback':'反馈', 'next state':'下一步状态', 'shared core':'共享 CORE', 'refined state':'更新后的状态',
 'representation · serial work · stopping policy':'表示 · 串行计算 · 停止策略',
 'REASONING INTERFACES':'推理接口',
 'Latent reasoning: discrete tokens, continuous feedback, and recurrent depth':'Latent reasoning：离散 token、连续反馈与循环深度',
 'SELECTED INTERACTIONS':'选择部分交互', 'SELECTION':'选择', 'find useful history':'找到有用历史',
 'STATE':'状态', 'retain what comes next':'保留后续可能需要的信息',
 'MOVEMENT':'搬运', 'bring data to execution':'把数据送到执行位置',
 'measure selection, memory traffic, and kernel time':'测量选择开销、显存流量与 kernel 耗时',
 'ATTENTION & COST':'注意力与成本',
 'Sparse attention: selected interactions and the costs of selection, state, and movement':'稀疏注意力：选择部分交互，以及选择、状态与搬运成本',
 '256 GPUS / ONE RESOURCE POOL':'256 张 GPU / 一个资源池',
 'one block = eight GPUs':'每个方块代表八张 GPU',
 '72 / SERVING':'72 / 推理服务', '8 / PLATFORM RESERVE':'8 / 平台保留', '176 / TRAINING':'176 / 训练',
 'then intersect the compute and memory constraints':'再联合检查计算预算与显存约束',
 'SERVING & TRAINING':'推理与训练',
 'GPU budgeting: an assumed fleet allocation followed by compute and memory constraints':'GPU 预算：假设的资源分配，再检查计算与显存约束',
 'FROM MOTION TO INTERACTION':'从动作到交互', 'MOTION DATA':'动作数据', 'SHARED DYNAMICS':'共享动力学',
 'BODY CONTROLLER':'全身控制器', 'TASK GOAL':'任务目标', 'CONTACT':'接触',
 'contact feedback updates the control state':'接触反馈更新控制状态', 'MOTION & CONTACT':'动作与接触',
 'Whole-body control: motion priors, shared dynamics, task goals and contact feedback':'全身控制：motion prior、共享动力学、任务目标与接触反馈',
 'SIMULATION EXECUTION PATH':'仿真执行路径', 'CONFIGURATION':'配置', 'intended values':'预期值',
 'RUNTIME':'运行时', 'loaded values':'实际加载值', 'TRAJECTORY':'轨迹', 'applied actions':'实际执行动作',
 'task evidence':'任务证据', 'check parameter delivery, dynamics, and scoring':'检查参数送达、动力学与评分',
 'SIMULATION AUDIT':'仿真审计',
 'Simulation: configured values, runtime state, executed trajectory and task score':'仿真：配置值、运行状态、执行轨迹与任务评分',
 'EXPECTATION':'预期', 'what should happen':'预期发生什么', 'OUTPUT':'产物', 'a candidate answer':'一个候选答案',
 'what was checked':'检查了什么', 'DECISION':'决策', 'what to do next':'下一步做什么',
 'DECISION AND VERIFICATION':'决策与验证', 'evaluate retention and transfer separately':'分别评估能力保留与迁移',
 'JUDGMENT & LEARNING':'判断与学习',
 'Critical thinking with agents: expectations, output, evidence, decisions and retained understanding':'与 agent 思考：预期、产物、证据、决策与保留的理解',
 'ONE CORE. SEVERAL EXECUTIONS.':'一个 core，多轮执行。', 'PRELUDE':'PRELUDE', 'SHARED CORE':'共享 CORE', 'CODA':'CODA',
 'repeat computation':'重复执行计算', 'unique weights ≠ executed work ≠ cached state':'唯一权重 ≠ 执行工作量 ≠ 缓存状态',
 'RECURRENT DEPTH':'循环深度',
 'Looped Transformers: shared weights, repeated execution, separate state costs':'Looped Transformer：共享权重、重复执行与独立的状态成本',
 'TARGET':'TARGET', 'hidden features':'隐藏层特征', 'PARALLEL DRAFT':'并行 DRAFT',
 'ROUND TIME / COMMITTED TOKENS':'轮次耗时 / 提交 TOKEN 数',
 'throughput = committed tokens / round time':'吞吐 = 提交 token 数 / 轮次耗时',
 'PARALLEL DRAFTING':'并行草稿',
 'DFlash: parallel proposals and verification, measured by time per committed token':'DFlash：并行提案与验证，以每个提交 token 的时间衡量收益',
 'SHALFUN / RESEARCH NOTES':'SHALFUN / 研究札记',
 'QUESTIONS WORTH EXPLORING':'值得深入的问题',
 'LEARNING SIGNAL':'学习信号', 'INFERENCE ECONOMICS':'推理成本',
 'COMPUTE ALLOCATION':'计算分配', 'SHARING & SPECIALIZATION':'共享与专门化',
 'STATE & RETRIEVAL':'状态与检索', 'POLICY':'策略', 'choose an action':'选择动作',
 'ENVIRONMENT':'环境', 'return an observation':'返回观察', 'VERIFIER':'验证器',
 'check the outcome':'检查结果', 'ACTION → FEEDBACK → LEARNING':'动作 → 反馈 → 学习',
 'verified outcomes → policy updates':'验证结果 → 策略更新',
 'DRAFT':'草稿', 'VERIFY':'验证', 'COMMIT':'提交', 'ONE TARGET PASS':'一次目标模型计算',
 're-sample':'重新采样', 'cheap proposals · exact correction · hardware-dependent gains':'廉价提案 · 精确修正 · 收益依赖硬件',
 'SERIAL DEPTH':'串行深度', 'PARALLEL WIDTH':'并行宽度',
 'draft':'起草', 'inspect':'检查', 'revise':'修改', 'test':'测试', 'answer':'回答',
 'SELECT':'选择', 'compare marginal quality gain per unit of compute':'比较单位计算量带来的质量增益',
 'TEXT':'文本', 'VISION':'视觉', 'AUDIO':'音频',
 'SHARED MULTIMODAL BACKBONE':'共享多模态骨干',
 'representation':'表示', 'objective':'目标函数', 'routing':'路由',
 'THE CONTEXT WINDOW':'上下文窗口', 'WORKING STATE':'工作状态', 'current facts and constraints':'当前事实与约束',
 'EXTERNAL MEMORY':'外部记忆', 'source · version · retrieval':'来源 · 版本 · 检索',
 'capacity ≠ recall ≠ correct use':'容量 ≠ 召回 ≠ 正确使用',
 'Agentic RL: the policy, environment, verifier and learning loop':'Agentic RL：策略、环境、验证器与学习循环',
 'Speculative decoding: draft, parallel verification, and accepted tokens':'投机解码：草稿、并行验证与接受的 token',
 'Test-time compute: serial revision, parallel candidates and selection':'测试时计算：串行修订、并行候选与选择',
 'Native multimodality: representation, objectives and routing in a shared model':'原生多模态：共享模型中的表示、目标与路由',
 'Context and memory: context capacity, working state and versioned external memory':'上下文与记忆：容量、工作状态与带版本外部记忆',
 'MODEL RESOURCE BUDGETS':'模型资源预算',
 'RESIDENT WEIGHTS':'常驻权重', 'total capacity':'总容量',
 'ACTIVE COMPUTE':'激活计算', 'work for this token':'当前 token 的计算',
 'PERSISTENT STATE':'持久状态', 'history × concurrency':'历史 × 并发',
 'COMMUNICATION':'通信', 'dispatch · move · synchronize':'分发 · 搬运 · 同步',
 'ARCHITECTURE & COST':'架构与成本',
 'Architecture: resident weights, active computation, persistent state and communication':'架构：常驻权重、激活计算、持久状态与通信',
 'ROCK':'石头', 'PAPER':'布', 'SCISSORS':'剪刀', 'POPULATION':'对手种群',
 'NON-TRANSITIVE PAYOFFS':'非传递收益',
 'training depends on the opponent distribution':'训练目标依赖对手分布',
 'OPPONENTS & CURRICULA':'对手与课程',
 'Self-play: a cycle of best responses and an opponent population':'自博弈：最优回应的循环与对手种群',
 'CONTENT':'内容', 'facts to inspect':'待检查的事实', 'AGENT':'智能体', 'TOOL':'工具',
 'AUTHORIZATION RECORD':'授权记录', 'authorize each tool action against its scope':'按授权范围检查工具动作',
 'AUTHORITY & BOUNDARIES':'授权与边界',
 'Agent security: data informs reasoning while authorization controls execution':'Agent 安全：数据为推理提供信息，授权控制执行',
 'STATE REQUIRED FOR RECOVERY':'恢复运行所需的状态',
 'CONTRACT':'任务契约', 'required outcome':'所需结果', 'ARTIFACT':'产物', 'current version':'当前版本',
 'EVIDENCE':'证据', 'checks that apply':'仍适用的检查', 'CHECKPOINT':'检查点', 'resume here':'从这里恢复',
 'resume from versioned artifacts and checks':'从带版本的产物与检查继续执行', 'STATE & RECOVERY':'状态与恢复',
 'Agent harness: task contract, versioned artifact, evidence and a recoverable checkpoint':'Agent harness：任务契约、带版本产物、证据与可恢复检查点',
 'CANDIDATES':'候选', 'JUDGE':'评估器', 'SCORE':'分数', 'OUTCOME':'任务结果',
 'independent check':'独立检查', 'SCORES & OBJECTIVES':'分数与目标',
 'Evaluation: candidate search, a proxy score and an independently checked outcome':'评测：候选搜索、代理分数与独立检查的任务结果',
}
for slug in generated:
    p = ROOT / (slug + '.svg')
    tree = ET.parse(p)
    for element in tree.iter():
        if not element.text:
            continue
        value = element.text
        if value in translations:
            element.text = translations[value]
        elif value.startswith('FIELD NOTE / '):
            element.text = value.replace('FIELD NOTE', '札记')
        elif value.startswith('path '):
            element.text = value.replace('path ', '路径 ')
        elif value.endswith('. Conceptual diagram; no measured data.'):
            kicker = value.split('. Conceptual')[0]
            element.text = translations[kicker] + '。机制示意，非实测数据。'
    for group in tree.findall('.//{http://www.w3.org/2000/svg}g'):
        if 'font-family' in group.attrib:
            group.set('font-family','Arial, "Noto Sans CJK SC", "Microsoft YaHei", sans-serif')
    tree.write(ROOT/(p.stem+'.zh.svg'),encoding='unicode')
print(f'Generated {len(generated)} Chinese SVG editions.')
