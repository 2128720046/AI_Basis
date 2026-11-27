from __future__ import annotations
import sys, csv, json, math, hashlib, argparse, platform, tempfile
from pathlib import Path
from collections import Counter

TMP = Path(tempfile.gettempdir())/'ai_basis_figures_20261127'
if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
TMP.mkdir(parents=True, exist_ok=True)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from PIL import Image, ImageOps, ImageDraw
parser=argparse.ArgumentParser(description="Generate verified GTSRB training figures from archived project results; does not train or run inference.")
parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
args=parser.parse_args()
ROOT=args.root.resolve(); OUT=args.output.resolve()
FIG=OUT/'figures'; DATA=OUT/'data'
for p in [OUT,FIG,DATA]: p.mkdir(parents=True,exist_ok=True)
def readj(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def readc(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources={}
def record(p):
    p=Path(p); sources[p.relative_to(ROOT).as_posix()]=sha(p)
def writec(name,rows,fields=None):
    with (DATA/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
labels=readj(ROOT/'metadata/label_map.json'); stats=readj(ROOT/'metadata/dataset_summary.json')
record(ROOT/'metadata/label_map.json');record(ROOT/'metadata/dataset_summary.json')
label={x['class_id']:x for x in labels}
experiments=readc(ROOT/'experiments/results.csv');record(ROOT/'experiments/results.csv')
histories={}; configs={}; shorts={}; run_dirs={}; summarys={}
for idx,e in enumerate(experiments):
    model='resnet18' if e['run_id'].startswith('RESNET') else 'vgg11'
    code=f'R{idx+1:02d}' if model=='resnet18' else f'V{idx-5:02d}'
    shorts[e['run_id']]=code
    d=ROOT/'outputs/runs'/model/e['run_id']; log=d
    if not (log/'metrics_history.csv').exists():log=ROOT/'training-logs'/model/e['run_id']
    record(log/'metrics_history.csv');record(log/'summary.json');record(log/'run.json')
    h=readc(log/'metrics_history.csv');histories[code]=h;run_dirs[code]=d
    assert [int(r['epoch']) for r in h]==list(range(1,len(h)+1))
    assert all(int(r['train_samples'])==31371 and int(r['val_samples'])==7830 for r in h)
    assert all(math.isfinite(float(r[k])) for r in h for k in ['train_loss','val_loss','train_accuracy','val_accuracy','val_macro_f1'])
    best=max(h,key=lambda r:(float(r['val_accuracy']),float(r['val_macro_f1']),-int(r['epoch'])))
    assert int(best['epoch'])==int(e['best_epoch'])
    for k in ['val_accuracy','val_macro_precision','val_macro_recall','val_macro_f1']:
        assert abs(float(best[k])-float(e[k]))<1e-12
    summarys[code]=readj(log/'summary.json')
    cp=d/'config.resolved.json'
    if cp.exists():configs[code]=readj(cp);record(cp)
    for r in h:r['experiment']=code;r['run_id']=e['run_id']
    writec(f'{code}_training_history.csv',h)
record(ROOT/'outputs/plot_data/resnet18_best_training_history.csv')
merged=readc(ROOT/'outputs/plot_data/resnet18_best_training_history.csv')
assert all(all(a[k]==b[k] for k in a) for a,b in zip(merged,histories['R06'])) and len(merged)==15

manifests={s:readc(ROOT/f'metadata/splits/{s}.csv') for s in ['train','val','test']}
for s,rs in manifests.items():
    record(ROOT/f'metadata/splits/{s}.csv')
    assert len(rs)==stats['counts'][s]
    assert Counter(int(r['label']) for r in rs)=={int(k):v for k,v in stats['class_counts'][s].items()}
assert not ({r['track_id'] for r in manifests['train']}&{r['track_id'] for r in manifests['val']})
for a,b in [('train','val'),('train','test'),('val','test')]:
    assert not ({r['file_sha256'] for r in manifests[a]}&{r['file_sha256'] for r in manifests[b]})
testlookup={r['sample_id']:r for r in manifests['test']}
evals={};preds={};cms={};pcs={}
for code in ['R06','V05']:
    d=run_dirs[code]/'evaluation/test'
    for name in ['metrics.json','predictions.csv','per_class.csv','confusion_matrix.csv','errors.csv']:record(d/name)
    raw=readj(d/'metrics.json');ps=readc(d/'predictions.csv'); preds[code]={p['sample_id']:p for p in ps}
    assert len(ps)==12630 and len(preds[code])==12630
    cm=np.zeros((43,43),dtype=np.int64)
    for p in ps:
        t=int(p['true_id']);q=int(p['pred_id']);assert t==int(testlookup[p['sample_id']]['label'])
        assert q==int(np.argmax([float(p[f'prob_{i}']) for i in range(43)]))
        cm[t,q]+=1
    stored=np.loadtxt(d/'confusion_matrix.csv',delimiter=',',dtype=np.int64);assert np.array_equal(cm,stored)
    tp=np.diag(cm);support=cm.sum(axis=1);pp=cm.sum(axis=0)
    pr=np.divide(tp,pp,out=np.zeros(43,dtype=float),where=pp>0);rec=tp/support
    f1=np.divide(2*pr*rec,pr+rec,out=np.zeros(43),where=(pr+rec)>0)
    met={'accuracy':tp.sum()/cm.sum(),'macro_precision':pr.mean(),'macro_recall':rec.mean(),'macro_f1':f1.mean(),'error_rate':1-tp.sum()/cm.sum(),'errors':int(cm.sum()-tp.sum()),'samples':int(cm.sum())}
    for k in ['accuracy','macro_precision','macro_recall','macro_f1']:assert abs(met[k]-raw[k])<0.000001
    assert met['errors']==len(readc(d/'errors.csv'))
    ev=[]
    for i in range(43):ev.append({'class_id':i,'name_zh':label[i]['name_zh'],'precision':pr[i],'recall':rec[i],'f1':f1[i],'support':int(support[i])})
    for a,b in zip(ev,readc(d/'per_class.csv')):
        for k in ['precision','recall','f1']:assert abs(a[k]-float(b[k]))<0.000001
    evals[code]=met;cms[code]=cm;pcs[code]=ev
    writec(f'{code}_test_per_class.csv',ev)
    np.savetxt(DATA/f'{code}_confusion_counts.csv',cm,fmt='%d',delimiter=',')
    np.savetxt(DATA/f'{code}_confusion_row_percent.csv',cm/support[:,None]*100,fmt='%.10f',delimiter=',')
writec('test_metrics.csv',[{'experiment':k,**v} for k,v in evals.items()])
writec('class_distribution.csv',[{'class_id':i,'name_zh':label[i]['name_zh'],**{s:stats['class_counts'][s][str(i)] for s in manifests}} for i in range(43)])

font_name='Arial' if any(f.name=='Arial' for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'
plt.rcParams.update({'font.family':font_name,'font.size':9,'axes.titlesize':10,'axes.labelsize':9.5,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'lines.linewidth':1.5,'lines.markersize':4,'grid.color':'#D8DFE5','grid.linewidth':.55,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
BLUE='#0072B2'; ORANGE='#D55E00'; GRAY='#6B7280'; GREEN='#009E73'
assets=[]
def savefig(fig,name,group):
    for ext in ['png','pdf','svg']:
        fig.savefig(FIG/f'{name}.{ext}',dpi=600 if group!=8 else 300)
    plt.close(fig);assets.append({'group':group,'file':name,'formats':['png','pdf','svg']})
def panel(ax,s):ax.set_title(s,loc='left',pad=9,fontweight='bold')
def grid(ax):ax.grid(axis='y',zorder=0);ax.set_axisbelow(True)

# Figure 1: categorical counts, fixed order and comparable panel scale.
fig,axs=plt.subplots(3,1,figsize=(5.76,5.6),layout='constrained',sharex=True,sharey=True)
for ax,s,c,title in zip(axs,['train','val','test'],[BLUE,ORANGE,GRAY],['(a) Training set','(b) Validation set','(c) Test set']):
    ax.bar(range(43),[stats['class_counts'][s][str(i)] for i in range(43)],color=c,width=.76,zorder=3)
    panel(ax,title);ax.set_ylabel('Samples');ax.set_ylim(0,1900);grid(ax)
axs[-1].set_xticks(range(0,43,2));axs[-1].set_xlabel('Class ID');savefig(fig,'fig01_class_distribution',1)

def learning(code,name):
    h=histories[code];x=np.arange(1,len(h)+1);best=int(next(e['best_epoch'] for e in experiments if shorts[e['run_id']]==code))
    fig,axs=plt.subplots(3,1,figsize=(5.76,5.9),layout='constrained',sharex=True)
    for ax,key,ttl in [(axs[0],'loss','(a) Loss'),(axs[1],'accuracy','(b) Accuracy')]:
        scale=100 if key=='accuracy' else 1
        for s,c,marker,ls in [('train',BLUE,'o','-'),('val',ORANGE,'s','--')]:
            ax.plot(x,[float(r[f'{s}_{key}'])*scale for r in h],color=c,marker=marker,linestyle=ls,label='Training' if s=='train' else 'Validation')
        panel(ax,ttl);ax.set_ylabel('Cross-entropy' if key=='loss' else 'Accuracy (%)');grid(ax);ax.legend(loc='best',frameon=False,ncol=2)
    axs[2].plot(x,[float(r['val_macro_f1'])*100 for r in h],color=ORANGE,marker='s',label='Validation')
    panel(axs[2],'(c) Macro-F1');axs[2].set_ylabel('Macro-F1 (%)');grid(axs[2]);axs[2].legend(frameon=False)
    axs[0].set_ylim(bottom=0);axs[1].set_ylim(0,102);axs[2].set_ylim(0,102)
    for ax in axs:ax.axvline(best,color=GRAY,linestyle=':',linewidth=1);ax.set_xlim(.6,len(h)+.4)
    axs[0].plot([],[],color=GRAY,linestyle=':',linewidth=1,label=f'Best epoch ({best})')
    axs[0].legend(loc='upper right',frameon=True,facecolor='white',edgecolor='none',framealpha=1,ncol=3,fontsize=8)
    axs[-1].set_xticks(x);axs[-1].set_xlabel('Epoch');savefig(fig,name,2 if code=='R06' else 3)
learning('R06','fig02_resnet18_training');learning('V05','fig03_vgg11_training')

fig,axs=plt.subplots(2,1,figsize=(5.76,5.5),layout='constrained')
for ax,group,title in [(axs[0],experiments[:6],'(a) ResNet18'),(axs[1],experiments[6:],'(b) VGG11')]:
    y=np.arange(6)
    ax.scatter([float(e['val_accuracy'])*100 for e in group],y-.13,c=BLUE,marker='o',s=30,label='Accuracy',zorder=3)
    ax.scatter([float(e['val_macro_f1'])*100 for e in group],y+.13,c=ORANGE,marker='s',s=27,label='Macro-F1',zorder=3)
    ax.set_yticks(y,[shorts[e['run_id']] for e in group]);ax.set_ylim(5.5,-1.2);ax.set_xlim(94,100);ax.set_xlabel('Validation score (%)')
    ax.grid(axis='x',zorder=0);panel(ax,title);ax.legend(frameon=False,ncol=2,loc='upper right')
savefig(fig,'fig04_validation_experiments',4)

fig,ax=plt.subplots(figsize=(5.76,3.2),layout='constrained')
keys=['accuracy','macro_precision','macro_recall','macro_f1']; y=np.arange(4)
for code,c,mark,off,lab in [('R06',BLUE,'o',-.14,'ResNet18'),('V05',ORANGE,'s',.14,'VGG11')]:
    vals=[evals[code][k]*100 for k in keys];ax.scatter(vals,y+off,c=c,marker=mark,s=38,label=lab,zorder=3)
    for value,yy in zip(vals,y+off):ax.text(value+.06,yy,f'{value:.2f}',fontsize=8.5,va='center')
ax.set_yticks(y,['Accuracy','Macro-Precision','Macro-Recall','Macro-F1']);ax.invert_yaxis();ax.set_xlim(94,100);ax.set_xlabel('Test score (%)');ax.grid(axis='x');ax.legend(frameon=False,loc='lower right');savefig(fig,'fig05_test_metrics',5)

for code,suffix,title in [('R06','a','(a) ResNet18'),('V05','b','(b) VGG11')]:
    cm=cms[code];norm=cm/cm.sum(axis=1)[:,None]*100
    fig,ax=plt.subplots(figsize=(5.76,5.45),layout='constrained')
    im=ax.imshow(norm,cmap='cividis',vmin=0,vmax=100,interpolation='nearest',aspect='equal')
    ticks=list(range(0,43,5))+[42];ax.set_xticks(ticks);ax.set_yticks(ticks)
    ax.set_xlabel('Predicted class ID');ax.set_ylabel('True class ID');panel(ax,title)
    cb=fig.colorbar(im,ax=ax,fraction=.043,pad=.025);cb.set_label('Within-class proportion (%)');cb.set_ticks([0,25,50,75,100])
    savefig(fig,f'fig06{suffix}_confusion_matrix',6)

for suffix,ids in [('a',list(range(22))),('b',list(range(22,43)))]:
    fig,axs=plt.subplots(1,2,figsize=(5.76,5.85),layout='constrained',sharey=True)
    y=np.arange(len(ids))
    for ax,key,title in [(axs[0],'recall','Recall'),(axs[1],'f1','F1')]:
        for code,c,m,off,lab in [('R06',BLUE,'o',-.15,'ResNet18'),('V05',ORANGE,'s',.15,'VGG11')]:
            ax.scatter([pcs[code][i][key]*100 for i in ids],y+off,color=c,marker=m,s=17,label=lab,zorder=3)
        ax.set_yticks(y,ids);ax.set_xlim(40,102);ax.set_xticks([40,60,80,100]);ax.set_xlabel(f'{title} (%)');ax.grid(axis='x');panel(ax,f'({"a" if key=="recall" else "b"}) {title}');ax.legend(frameon=False,loc='upper left',fontsize=8)
    axs[0].set_ylim(len(ids)-.5,-2.0);axs[0].set_ylabel('Class ID');savefig(fig,f'fig07{suffix}_per_class',7)

# Deterministic case selection: top confusion, weakest class, then highest-confidence other pair.
cases=[]
for code in ['R06','V05']:
    errors=[p for p in preds[code].values() if p['true_id']!=p['pred_id']]
    pairs=Counter((int(p['true_id']),int(p['pred_id'])) for p in errors)
    top=sorted(pairs,key=lambda k:(-pairs[k],k))[0]
    weakest=min(pcs[code],key=lambda p:(p['f1'],p['class_id']))['class_id']
    selections=[]
    candidates=sorted([p for p in errors if (int(p['true_id']),int(p['pred_id']))==top],key=lambda p:(float(p['confidence']),p['sample_id']))
    selections.append((candidates[len(candidates)//2],'最高频混淆类别对中置信度中位样本'))
    candidates=sorted([p for p in errors if int(p['true_id'])==weakest and p['sample_id']!=selections[0][0]['sample_id']],key=lambda p:(float(p['confidence']),p['sample_id']))
    selections.append((candidates[len(candidates)//2],'最低F1类别错误中的置信度中位样本'))
    candidates=sorted([p for p in errors if p['sample_id'] not in {x[0]['sample_id'] for x in selections} and (int(p['true_id']),int(p['pred_id']))!=top and int(p['true_id'])!=weakest],key=lambda p:(-float(p['confidence']),p['sample_id']))
    selections.append((candidates[0],'其余类别对中最高记录置信度样本，样本ID打破并列'))
    for p,rule in selections:
        rec=testlookup[p['sample_id']];path=ROOT/'data/gtsrb'/rec['relative_path'];assert sha(path)==rec['file_sha256'];record(path)
        cases.append({'experiment':code,'sample_id':p['sample_id'],'true_id':int(p['true_id']),'pred_id':int(p['pred_id']),'confidence':float(p['confidence']),'relative_path':rec['relative_path'],'selection_rule':rule})
writec('selected_error_cases.csv',cases)
fig,axs=plt.subplots(2,3,figsize=(5.76,4.0),layout='constrained')
for j,(ax,c) in enumerate(zip(axs.flat,cases)):
    img=Image.open(ROOT/'data/gtsrb'/c['relative_path']).convert('RGB')
    ax.imshow(img,interpolation='nearest');ax.set_axis_off()
    ax.set_title(f'({chr(97+j)}) {"ResNet18" if c["experiment"]=="R06" else "VGG11"}',fontsize=9,pad=5)
    ax.text(.5,-.06,f'T: {c["true_id"]}   P: {c["pred_id"]}\nConfidence: {c["confidence"]*100:.2f}%',transform=ax.transAxes,ha='center',va='top',fontsize=8.5)
savefig(fig,'fig08_error_examples',8)

# Auxiliary contacts for inspection only, not distributed.
thumbs=[]
for a in assets:
    im=Image.open(FIG/f'{a["file"]}.png').convert('RGB');im.thumbnail((410,430))
    canvas=Image.new('RGB',(440,470),'white');canvas.paste(im,((440-im.width)//2,20));ImageDraw.Draw(canvas).text((10,450),a['file'],fill='black');thumbs.append(canvas)
sheet=Image.new('RGB',(440*3,470*math.ceil(len(thumbs)/3)),'#e5e7eb')
for i,im in enumerate(thumbs):sheet.paste(im,((i%3)*440,(i//3)*470))
sheet.save(TMP/'figure_contact.png')


writec('experiment_mapping.csv',[{'experiment':shorts[e['run_id']],**e} for e in experiments])
titles={1:'Class distribution',2:'ResNet18 learning curves',3:'VGG11 learning curves',4:'Validation experiment comparison',5:'Final test metrics',6:'Row-normalized test confusion matrix',7:'Per-class test recall and F1',8:'Selected test errors'}
notes={1:'Fixed train/validation/test split; shared sample-count scale.',2:'Complete 15 epochs; dotted line: best validation epoch 8. No smoothing.',3:'Complete 10 epochs; dotted line: best validation epoch 9. No smoothing.',4:'R01-R06 and V01-V06 map to experiment_mapping.csv; metrics from best validation epoch.',5:'Single selected checkpoint per model; no repeated-seed uncertainty estimate.',6:'Rows: true class; columns: predicted class. Each row sums to 100%.',7:'Part a: class IDs 0-21; part b: 22-42. Axis limited to 40-102%; all observations included.',8:'T=true class ID; P=predicted class ID. Confidence rounded to 2 decimals; 100.00% can result from rounding. Cases are selected, not a random sample.'}
writec('figure_inventory.csv',[{'figure_group':a['group'],'title':titles[a['group']],'png':'figures/'+a['file']+'.png','pdf':'figures/'+a['file']+'.pdf','svg':'figures/'+a['file']+'.svg','note':notes[a['group']]} for a in assets])
manifest={'schema_version':2,'generated_on':'2026-11-27','scope':'Independent figures and data; no final report included','input_sha256':sources,'figures':assets,'metric_units':{'scores':'CSV fractions in [0,1]; plotted as percent','confusion_row_percent':'Percent in CSV and figures','loss':'Cross-entropy; unscaled','distribution':'Sample counts'},'class_map':'metadata/label_map.json','case_selection':'Highest-frequency confusion-pair median, weakest-class median, highest remaining confidence; ties by sample_id','verification':{'all_epoch_series_contiguous':True,'all_best_metrics_match_index':True,'merged_R06_matches_complete_history':True,'test_metrics_recomputed_from_predictions':True,'test_confusion_exact_match':True,'test_per_class_match_tolerance':1e-6,'split_track_and_hash_overlap':0},'notes':['Five nonselected VGG11 complete configuration snapshots unavailable; settings use experiment index and logged learning rates.','No training or inference was executed; statistics recomputed from saved predictions.','Models differ in learning rate, device and epoch budget; comparison does not isolate architecture causality or training speed.','No multiple-seed repetitions; no error bars or significance claims.','ResNet18 selected run records a dirty worktree; commit hash alone is insufficient for exact source reconstruction.']}
for name in ['src/traffic_sign/models/resnet.py','src/traffic_sign/models/vgg.py','src/traffic_sign/data/dataset.py','src/traffic_sign/evaluation/metrics.py','outputs/runs/resnet18/RESNET18_RESUME_20261123T141432Z_810563b8/model.txt','outputs/runs/resnet18/RESNET18_RESUME_20261123T141432Z_810563b8/environment.json']:
    record(ROOT/name)
manifest['generation_environment']={'python':platform.python_version(),'matplotlib':matplotlib.__version__,'numpy':np.__version__,'pillow':__import__('PIL').__version__,'font':font_name}
manifest['output_sha256']={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'}
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'output':str(OUT),'figure_count':len(assets),'metrics':evals},ensure_ascii=False,indent=2))
