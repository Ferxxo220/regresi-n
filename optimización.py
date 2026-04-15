import numpy as np
import matplotlib.pyplot as plt


x = np.array([30, 35, 45, 50, 60, 70, 80, 90, 100, 120])
y = np.array([8.5, 10.2, 13.0, 14.5, 18.2, 20.1, 23.5, 26.2, 30.5, 35.0])


x_mean, y_mean = np.mean(x), np.mean(y)
x_prime = x - x_mean
y_prime = y - y_mean


def sse_function(beta1):
    predictions = beta1 * x_prime
    return np.sum((y_prime - predictions)**2)


def golden_section_search(f, a, b, tol):
    phi = (1 + 5**0.5) / 2  
    resphi = 2 - phi
    
    
    x1 = a + resphi * (b - a)
    x2 = b - resphi * (b - a)
    
    f1, f2 = f(x1), f(x2)
    
    while abs(b - a) > tol:
        if f1 < f2:
            b = x2
            x2 = x1
            f2 = f1
            x1 = a + resphi * (b - a)
            f1 = f(x1)
        else:
            a = x1
            x1 = x2
            f1 = f2
            x2 = b - resphi * (b - a)
            f2 = f(x2)
            
    return (a + b) / 2


beta1_opt = golden_section_search(sse_function, 0, 1, 0.001)


plt.figure(figsize=(12, 5))


plt.subplot(1, 2, 1)
plt.scatter(x_prime, y_prime, color='red', label='Datos Centrados')
x_vals = np.linspace(min(x_prime), max(x_prime), 100)
for b in [0.1, 0.3, 0.5, 0.7, 0.9]:
    plt.plot(x_vals, b * x_vals, '--', alpha=0.5, label=f'β1={b}')
plt.plot(x_vals, beta1_opt * x_vals, 'blue', linewidth=2, label=f'Óptima: {beta1_opt:.3f}')
plt.title('Comparativa de Pendientes')
plt.xlabel('x\' (Metros Cuadrados Centrados)')
plt.ylabel('y\' (Renta Centrada)')
plt.legend()
plt.grid(True)


plt.subplot(1, 2, 2)
betas = np.linspace(0, 1, 11)
errors = [sse_function(b) for b in betas]
plt.plot(betas, errors, 'o-', color='green')
plt.axvline(beta1_opt, color='red', linestyle='--', label=f'Mínimo en β1={beta1_opt:.3f}')
plt.title('Paisaje del Error (SSE)')
plt.xlabel('Valor de β1')
plt.ylabel('Suma de Errores al Cuadrado')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

print(f"La pendiente óptima encontrada es: {beta1_opt:.4f}")