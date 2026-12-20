def plot_loss(histories):
    import matplotlib.pyplot as plt
    for name,values in histories.items(): plt.plot(values,label=name)
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.yscale('log'); plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
    return plt.gca()
