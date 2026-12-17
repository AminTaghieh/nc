"""
summarize.py  --  one table with the key numbers of every run (final epoch).

    python summarize.py

Writes figures/summary.csv and figures/summary_table.tex (the same table in LaTeX).
"""
import os
import pandas as pd

RUNS = ['vit_cifar10', 'vit_cifar10_wd0', 'vit_cifar10_mse', 'text_agnews', 'text_agnews_wd0', 'cnn_cifar10']
NAMES = {'vit_cifar10': 'ViT, wd 0.1, CE', 'vit_cifar10_wd0': 'ViT, wd 0, CE', 'vit_cifar10_mse': 'ViT, wd 0.1, MSE',
         'text_agnews': 'Text, wd 0.1, CE', 'text_agnews_wd0': 'Text, wd 0, CE', 'cnn_cifar10': 'CNN, wd 5e-4, CE'}

rows = []
for run in RUNS:
    f = os.path.join('runs', run, 'measurements', 'last_layer.csv')
    if not os.path.exists(f):
        continue
    last = pd.read_csv(f)
    layers = pd.read_csv(os.path.join('runs', run, 'measurements', 'layers.csv'))
    e = last['epoch'].max()
    d = last[last['epoch'] == e].iloc[0]
    s = layers[layers['epoch'] == e].sort_values('layer')
    r = {'run': run, 'name': NAMES[run], 'epoch': int(e),
         'train_acc': d['accuracy'], 'test_acc': d['test_accuracy'],
         'NC1': d['Sw_invSb'], 'NC2_normM': d['norm_M_CoV'], 'NC2_cosM': d['cos_M'],
         'NC2_cosW': d['cos_W'], 'NC3': d['W_M_dist'], 'NC4': d['NCC_mismatch'],
         'NC1_first_layer': s['NC1'].iloc[0], 'NC1_last_layer': s['NC1'].iloc[-1],
         'ncc_test_first': s['ncc_test_acc'].iloc[0], 'ncc_test_last': s['ncc_test_acc'].iloc[-1]}
    if 'frac_within_seq' in s.columns:
        r['within_seq_first'] = s['frac_within_seq'].iloc[0]
        r['within_seq_last'] = s['frac_within_seq'].iloc[-1]
        r['between_last'] = s['frac_between'].iloc[-1]
        a = s[s['layer'] >= 1]
        r['attn_rank_mean'] = a['attn_mean_rank'].mean()
        r['attn_rank_min_layer'] = int(a.loc[a['attn_mean_rank'].idxmin(), 'layer'])
        r['lazy_layers'] = int((a['attn_max_rank'] < 1.5).sum())
    rows.append(r)

df = pd.DataFrame(rows)
os.makedirs('figures', exist_ok=True)
df.to_csv(os.path.join('figures', 'summary.csv'), index=False)
pd.set_option('display.width', 250)
print(df.round(4).to_string())

# The same table in LaTeX
lines = [r'\begin{tabular}{@{}lcccccccc@{}}', r'\toprule',
         r'Run & train acc & test acc & NC1 & NC2 (norm) & NC2 (angle) & NC3 & NC4 & epoch\\\midrule']
for _, r in df.iterrows():
    lines.append('%s & %.2f\\%% & %.2f\\%% & %.3g & %.3f & %.3f & %.3f & %.4f & %d\\\\'
                 % (r['name'], 100 * r['train_acc'], 100 * r['test_acc'], r['NC1'], r['NC2_normM'],
                    r['NC2_cosM'], r['NC3'], r['NC4'], r['epoch']))
lines += [r'\bottomrule', r'\end{tabular}']
with open(os.path.join('figures', 'summary_table.tex'), 'w') as f:
    f.write('\n'.join(lines) + '\n')
