import nbformat as nbf
from nbclient import NotebookClient
from pathlib import Path
p=Path(__file__).resolve().parent
nb=nbf.v4.new_notebook()
md=nbf.v4.new_markdown_cell; code=nbf.v4.new_code_cell
nb.cells=[
md("# PolyCrystFormer v0.1\n### Physics-informed Transformer for polymer crystal growth\nResearch prototype for Dr. John Onyango Agumba. Use this notebook inside the extracted project folder. See README for formulation, limits and reproduction instructions."),
md("## 1. Environment and experimental measurements\nThe 12 observations are rounded values digitized from Figure 4.31 (Agumba, 2016), not raw measurements. Crystal **length**, not crystallinity, is the observable."),
code("import sys, torch, numpy as np, pandas as pd, matplotlib.pyplot as plt\nfrom pathlib import Path\nfrom polycryst import *\nfrom train import load_model, fit_synthetic, experimental\ntorch.set_num_threads(2)\nprint(sys.version.split()[0], 'PyTorch', torch.__version__)\nraw=pd.read_csv('data/p3ht_growth.csv')\nraw"),
md("## 2. Physical simulator and independent splits\nThe synthetic truth includes a relaxing mobility state. Its nominal physics prior omits that state, making the prior intentionally imperfect. These synthetic labels are not P3HT experimental results."),
code("x,y,h=make_synthetic(192,101)\nxv,yv,hv=make_synthetic(48,202)\nxt,yt,ht=make_synthetic(64,303)\nxo,yo,ho=make_synthetic(64,404,'ood')\nprint('train, val, ID test, OOD test:',x.shape,xv.shape,xt.shape,xo.shape)\nprint('Input features: time, temperature, max hazard, optimum, width, capacity, relaxation, initial length')"),
md("## 3. Model and physics loss\nThe growth decoder solves the interval-integrated kinetic equation exactly. A physics-aware biased causal attention block predicts bounded hazard corrections. The nominal-hazard residual is a soft regularizer, not an exact PDE residual."),
code("import inspect\nprint(inspect.getsource(PhysicsAttention))\nprint(inspect.getsource(PolyCrystFormer))"),
code("model=load_model('PolyCrystFormer',42)\nprint('Trainable architecture parameters:',sum(p.numel() for p in model.parameters() if p.requires_grad))\nwith torch.no_grad():\n    total,data,prior=loss_fn(model,xv,yv,.01)\nprint('Validation loss, data loss, prior penalty:',float(total),float(data),float(prior))"),
md("## 4. Optional retraining\nThe full 45-epoch, three-seed benchmark was already executed to produce the included checkpoints and CSVs. Set the switch below to True to reproduce all training."),
code("RETRAIN=False\nif RETRAIN:\n    fit_synthetic(45)\n    experimental()\n    from figures import generate\n    generate()\nelse:\n    print('Reading the executed benchmark and trained checkpoints.')"),
md("## 5. Synthetic performance and ablation\nID/OOD trajectories are held out from training and model selection. RMSE is expressed in chosen micrometer-equivalent units, not observed measurement error. Seed SD measures training variability."),
code("sm=pd.read_csv('results/synthetic_metrics.csv')\nsm.groupby(['model','split']).RMSE_um.agg(['mean','std']).round(4)"),
code("from IPython.display import display, Image\ndisplay(Image(filename='results/synthetic_benchmark.png',width=850))\ndisplay(Image(filename='results/thermal_attention.png',width=950))"),
md("## 6. Experimental transfer\nFreeze the synthetic backbone. Use the 3 h observation as each initial state; learn only shared effective capacity and separate effective rates on the 6, 9 and 12 h points. Forecast the four held-out points at 18 and 24 h. The fixed nominal optimum, width and relaxation are assumptions, not measured P3HT constants."),
code("pd.read_csv('results/experimental_calibration.csv').round(4)"),
code("em=pd.read_csv('results/experimental_metrics.csv')\nem.round(4)"),
code("ep=pd.read_csv('results/experimental_predictions.csv')\nep[(ep.partition=='holdout')].round(3)"),
code("display(Image(filename='results/p3ht_forecast.png',width=900))"),
md("## 7. User-defined synthetic thermal history\nIllustrative descriptor inputs within the synthetic training range. This is a what-if computation, not a real-polymer prediction."),
code("hours=np.arange(1,25); temp=np.r_[np.full(8,54.),np.full(8,62.),np.full(8,67.)]\nlength,rate=predict_schedule(model,hours,temp,initial_length_um=5,capacity_um=60,kmax=2.,optimum_C=60,width_C=16,relaxation_h=4.8)\nfig,ax=plt.subplots(figsize=(7,3));ax.plot(hours,length,marker='.',label='Synthetic schedule forecast');ax.set(xlabel='Elapsed hours',ylabel='Length (µm equivalent)');ax.legend();display(fig);plt.close(fig)"),
md("## 8. Automated tests and interpretation\nThe six tests cover causal invariance to future temperatures, nonnegative hazard, bounded monotonic growth, initial condition, finite gradients, and independent/reproducible synthetic data. The OOD ablation can show that soft regularization toward incomplete physics hurts predictive transfer. Attention bias is not proven independently beneficial. Real P3HT evidence is four held-out points from two digitized curves; generalization to new materials remains unvalidated."),
code("import unittest\nfrom test_polycryst import TestPolyCrystFormer\nsuite=unittest.defaultTestLoader.loadTestsFromTestCase(TestPolyCrystFormer)\nresult=unittest.TextTestRunner(verbosity=2).run(suite)\nassert result.wasSuccessful()"),
]
nb.metadata.kernelspec={"display_name":"Python 3","language":"python","name":"python3"}
nb.metadata.language_info={"name":"python","version":"3.12"}
# The hosted execution environment prohibits Jupyter TCP sockets; use the
# same IPython interactive shell to genuinely execute cells sequentially in-process.
import os
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from matplotlib_inline.backend_inline import set_matplotlib_formats
os.chdir(p)
shell=InteractiveShell.instance()
set_matplotlib_formats('png')
count=0
for cell in nb.cells:
    if cell.cell_type!='code': continue
    count+=1
    with capture_output() as cap:
        result=shell.run_cell(cell.source,store_history=True)
    if result.error_before_exec or result.error_in_exec:
        print(cap.stdout,cap.stderr)
        raise RuntimeError(f'Cell {count} failed') from (result.error_before_exec or result.error_in_exec)
    cell.execution_count=count
    outputs=[]
    if cap.stdout: outputs.append(nbf.v4.new_output('stream',name='stdout',text=cap.stdout))
    if cap.stderr: outputs.append(nbf.v4.new_output('stream',name='stderr',text=cap.stderr))
    for rich in cap.outputs:
        outputs.append(nbf.v4.new_output('display_data',data=rich.data,metadata=rich.metadata or {}))
    cell.outputs=outputs
nb.metadata['execution_note']='Executed sequentially in-process with IPython InteractiveShell; hosted Jupyter TCP transport unavailable.'

nbf.write(nb,p/'PolyCrystFormer-Executed.ipynb')
print('Notebook executed')
