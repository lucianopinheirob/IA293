#%%
import numpy as np

m = 10 # Nº de amostras em cada coluna
K = 5 # Nº máximo de cols de A


a0 = np.linspace(-1, 1, m).reshape(-1,1)
eps = np.random.normal(0, 0.25, size=(m, 1))

b = np.tan(a0) + eps

P0 = np.linalg.inv((a0.T @ a0))
x0 = P0 @ a0.T @ b

#print(a0)
#print(a0**2)

xk = x0
Pk = P0
Ak = a0

xks = np.zeros((K,K))
xks[0][0] = x0

for k in range(1, K):
    ak = a0 ** (k+1)
    #print(ak)
    
    q = Ak.T @ ak
    y = Pk @ q
    w = 1 / (ak.T @ ak - q.T @ y)

    # Atualização
    aux = np.vstack((y, -1))
    xk = np.vstack((xk, 0)) - w * ((ak - Ak @ y).T @ b) * aux
    Pk = np.vstack((np.hstack((Pk, np.zeros((np.shape(Pk)[0],1)))) , np.zeros((1, np.shape(Pk)[1]+1)))) + w * aux @ aux.T
    Ak = np.hstack((Ak, ak))
    for i in range(k+1):
        xks[i][k] = xk[i]

x_lote = np.linalg.inv(Ak.T @ Ak) @ Ak.T @ b
print(xks)
print(xk)
print(x_lote)

#%%

# Plot gerado pelo Gepeto

import matplotlib.pyplot as plt

# Pontos usados para desenhar curvas suaves
t_plot = np.linspace(-1, 1, 500)

plt.figure(figsize=(10, 6))

# Função verdadeira
plt.plot(
    t_plot,
    np.tan(t_plot),
    color="black",
    linestyle="--",
    linewidth=2,
    label="tan(t)"
)

# Dados com ruído
plt.scatter(
    a0[:, 0],
    b[:, 0],
    color="black",
    s=25,
    label="Amostras"
)

# Curva correspondente a cada conjunto de parâmetros
for k in range(K):

    y_estimado = np.zeros_like(t_plot)

    for i in range(k + 1):
        y_estimado += xks[i, k] * t_plot ** (i + 1)

    plt.plot(
        t_plot,
        y_estimado,
        label=f"Modelo com {k + 1} parâmetros"
    )

plt.xlabel("t")
plt.ylabel("y")
plt.title("Aproximações polinomiais de tan(t)")
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()


#%%

a = [1,2,3,2,1]
n = a.sort()
print(n)
print(a)

#%%
import numpy as np


def bissec(k):
    arr = [0]
    if k == 2:
        arr.append(1/2)
        return arr
    if k == 3:
        arr.append(1/2)
        arr.append(1/4)
        return arr
    dens = [2**i for i in range(1,k-1)]
    for den in dens:
        for i in range(den):
            if i % 2 == 1:
                arr.append(i/den)
            if len(arr) >= k:
                break
    return arr
        
seq_bissec = np.array(bissec(5)).reshape(-1,1)
t = np.linspace(0, 1, 6).reshape(-1,1)
print(t)
print(seq_bissec)
a = np.maximum(0, t-seq_bissec[1])
print(a)




#%%

m = 20 # Nº de amostras em cada coluna
K = 5 # Nº máximo de cols de A

seq_bissec = np.array(bissec(K-1))
t = np.linspace(0, 1, m).reshape(-1,1)


# Chapéu mexicano foi uma indicação do Gepeto
b = (1 - 100 * (t - 0.5)**2) * np.exp(-50 * (t - 0.5)**2)

a0 = np.ones((m, 1))
#print(a0)
P0 = np.linalg.inv((a0.T @ a0))
x0 = P0 @ a0.T @ b

#print(t)
#print(a0**2)

xk = x0
Pk = P0
Ak = a0

xks = np.zeros((K,K))
xks[0][0] = x0

for k in range(0, K-1):
    ak = np.maximum(0, t-seq_bissec[k])
    #print(ak)
    
    q = Ak.T @ ak
    y = Pk @ q
    w = 1 / (ak.T @ ak - q.T @ y)

    # Atualização
    aux = np.vstack((y, -1))
    xk = np.vstack((xk, 0)) - w * ((ak - Ak @ y).T @ b) * aux
    Pk = np.vstack((np.hstack((Pk, np.zeros((np.shape(Pk)[0],1)))) , np.zeros((1, np.shape(Pk)[1]+1)))) + w * aux @ aux.T
    Ak = np.hstack((Ak, ak))
    for i in range(k+2):
        xks[i][k+1] = xk[i]

print(Ak)
print(t)
print(seq_bissec)
#x_lote = np.linalg.inv(Ak.T @ Ak) @ Ak.T @ b
#print(xks)
#print(xk)
#print(x_lote)

#%%

# Plot gerado pelo gepeto

import matplotlib.pyplot as plt

t_plot = np.linspace(0, 1, 500)

plt.figure(figsize=(10, 6))

# Função verdadeira
plt.plot(
    t_plot,
    (1 - 100 * (t_plot - 0.5)**2) * np.exp(-50 * (t_plot - 0.5)**2),
    color="black",
    linestyle="--",
    linewidth=2,
    label="Chapéu mexicano"
)

# Amostras utilizadas
plt.scatter(
    t[:, 0],
    b[:, 0],
    color="black",
    s=30,
    label="Amostras"
)

# Modelo correspondente a cada x_k
for k in range(K):

    # Termo constante
    y_estimado = xks[0, k] * np.ones_like(t_plot)

    # Funções-base lineares por partes
    for i in range(1, k + 1):
        no = seq_bissec[i - 1]

        y_estimado += (
            xks[i, k]
            * np.maximum(0, t_plot - no)
        )

    plt.plot(
        t_plot,
        y_estimado,
        label=f"Modelo com {k + 1} parâmetros"
    )

plt.xlabel("t")
plt.ylabel("y")
plt.title("Aproximações lineares por partes do chapéu mexicano")
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()