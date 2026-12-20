from time import perf_counter
from mathforge.models import LinearRegression

def compare_optimizers(X, y, optimizers, epochs=500):
    results = []
    for name, optimizer in optimizers.items():
        model = LinearRegression(optimizer)
        start = perf_counter()
        model.fit(X, y, epochs)
        results.append({"name": name, "seconds": perf_counter()-start,
                        "final_loss": model.history_[-1], "history": model.history_})
    return results
