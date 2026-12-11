# ============  VISUALIZATION FUNCTIONS ============

import pandas as pd
import matplotlib.pyplot as plt
import os

def add_target_and_data(fig, ax, x, y, X, Y, Z, ZY, W, delta_arrows=0.04, lw_arrows=1, mutation_scale_arrows=8,
                         lw_target=2, ms_data=30, color_value='tab:red', color_deriv='tab:green',
                         lw_deriv_marker=1.5):

    ax.plot(x, y, label=r'$u^*(x)$', color='black', linewidth=lw_target)
    ax.scatter(X, Y, s=ms_data, label=r'value data $(x_i, y_i)$', color=color_value, zorder=5)
    ax.scatter(Z, ZY, s=ms_data, label=r'derivative data $(z_j, d_j)$', color=color_deriv, zorder=5, marker='x',
               linewidths=lw_deriv_marker)
    delta = delta_arrows
    for zj, wj, y0 in zip(Z, W, ZY):
        x1, x2 = zj - delta, zj + delta
        y1, y2 = y0 - delta * wj, y0 + delta * wj
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "<->",
                "color": color_deriv,
                "lw": lw_arrows,
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": mutation_scale_arrows,
            },
        )
        
        
def plot_model(x, y, X, Y, Z, ZY, W, model, filename=None, verbose=False, ax=None, title=None, legend=True, labelize=True):
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 10))
    else:
        fig = ax.figure
        
    add_target_and_data(fig, ax, x, y, X, Y, Z, ZY, W) # Data points and u*

    ax.plot(x, model['y_pred'], label=f"{list(model.keys())[0]} prediction", color='tab:red', linewidth=2, linestyle='--', zorder=2)
    ax.fill_between(x, model['y_pred'] -   model['sigma3'], model['y_pred'] +   model['sigma3'], color='tab:red', alpha=0.2, label=f"{list(model.keys())[0]} uncertainty (± std)")

    ax.grid()
    if labelize:
        ax.set_xlabel("x")
        ax.set_ylabel("u(x)")
    if legend:
        ax.legend()

    if title is not None:
        ax.set_title(title)
    else:
        ax.set_title("KRR vs PI regression comparison")

    if filename is not None:
        fig.savefig(filename, bbox_inches='tight')
        
    return fig, ax

def vis_comparison_krr_pi(x, y, X, Y, Z, ZY, W, krr_model, pi_model, filename=None, verbose=False, ax=None,
                           title=None, legend=True, labelize=True, delta_arrows=0.04, lw_arrows=1,
                           mutation_scale_arrows=8, lw_target=2, lw_pred=2, ms_data=30,
                           color_value='tab:red', color_deriv='tab:green',
                           color_krr='tab:red', color_pi='tab:blue',
                           title_fontsize=20, label_fontsize=20, legend_fontsize=14, tick_fontsize=None,
                           spine_linewidth=None, legend_kwargs=None, savefig_kwargs=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 10))
    else:
        fig = ax.figure


    ax.plot(x, krr_model['y_pred'], label='KRR prediction', color=color_krr, linewidth=lw_pred, linestyle='--', zorder=2)
    ax.fill_between(x, krr_model['y_pred'] -   krr_model['sigma3'], krr_model['y_pred'] +   krr_model['sigma3'], color=color_krr, alpha=0.2, label='KRR uncertainty')

    ax.plot(x, pi_model['y_pred'], label='PIKS prediction', color=color_pi, linewidth=lw_pred, linestyle='-.', zorder=3)
    ax.fill_between(x, pi_model['y_pred'] -   pi_model['sigma3'], pi_model['y_pred'] +   pi_model['sigma3'], color=color_pi, alpha=0.2, label='PIKS uncertainty')

    add_target_and_data(fig, ax, x, y, X, Y, Z, ZY, W, delta_arrows=delta_arrows, lw_arrows=lw_arrows,
                         mutation_scale_arrows=mutation_scale_arrows, lw_target=lw_target, ms_data=ms_data,
                         color_value=color_value, color_deriv=color_deriv) # Data points and u*
    
    ax.grid()
    if labelize:
        ax.set_xlabel("x", fontsize=label_fontsize)
        ax.set_ylabel("u(x)", fontsize=label_fontsize)
    if tick_fontsize is not None:
        ax.tick_params(axis='both', labelsize=tick_fontsize)
    if spine_linewidth is not None:
        for spine in ax.spines.values():
            spine.set_linewidth(spine_linewidth)
        ax.tick_params(width=spine_linewidth)
    if legend:
        ax.legend(fontsize=legend_fontsize, **(legend_kwargs or {}))

    if title is not None:
        ax.set_title(title, fontsize=title_fontsize)
    else:
        ax.set_title("KRR vs PI regression comparison", fontsize=title_fontsize)

    if filename is not None:
        fig.savefig(filename, bbox_inches='tight', **(savefig_kwargs or {}))
        
    

    
    # Prepare a small pandas table with a compilation of the hyperparameters and metrics of the two models (RKHS norm, sigma1, sigma3)
    summary = pd.DataFrame({
        "Model": ["KRR", "PI regression"],
        "Lambda": [krr_model['lambda'], pi_model['lambda']],
        "Gamma": [None, pi_model['gamma']],
        "Lengthscale": [krr_model['ell'], pi_model['ell']],
        "RKHS norm": [krr_model['rkhs_norm'], pi_model['rkhs_norm']],
        "max sigma 1": [krr_model['sigma1'].max(), pi_model['sigma1'].max()],
        "max sigma 3": [krr_model['sigma3'].max(), pi_model['sigma3'].max()],
    })
    
    if verbose: 
        print(summary)
        
    return fig, ax, summary


