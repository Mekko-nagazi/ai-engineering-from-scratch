import numpy as np

rng = np.random.default_rng(42)

X = rng.uniform(low=1, high=5, size=(200, 2))
y = X[:, 0] + X[:, 1] 

w = rng.uniform(low=-1, high=1, size=2) 
b = 0.0

lr = 0.01
for step in range(50000):
    pred = X @ w + b
    error = pred - y
    loss = np.mean(error**2)
    
    grad_w = (X.T @ error * 2) / len(X)
    grad_b = (2 * error).mean()
    
    w -= lr * grad_w
    b -= lr * grad_b
    
    if step % 50 == 0:
        print(f"step {step:4d}  loss={loss:.8f}  w={w.round(4)}  b={b:+.4f}")
        
X_test1 = np.array([7.0, 5.0])
X_test2 = np.array([20.0, 30.0])
X_test3 = np.array([-3.0, 8.0])

print(X_test1 @ w + b)
print(X_test2 @ w + b)
print(X_test3 @ w + b)