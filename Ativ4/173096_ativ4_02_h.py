#%%
import numpy as np

n = 2 # Ordem do sist autorregresivo
N = 30 # N de amostras geradas
theta = np.array([[1.4, -0.6]])
h0 = np.array([[0, 1]])
A = np.zeros((N, n))
b = np.zeros((N,1))
A[0] = np.array([[0, 1]])
#print(A[0])
#print(b)

eps = np.random.normal(0, 0.1, size=(N, 1))

b[0] = np.dot(theta, A[0])
aux = np.array([[b[0][0], 2]])

A[1] = aux

for i in range(0,N):
    b[i] = np.dot(theta, A[i]).item() + eps[i]
    if i < N-1:
        A[i+1] = np.array([[b[i][0], A[i][0]]])

#print(A)
#print(b)
# %%

# Sol. em lote
x_lote = np.linalg.inv(A.T @ A) @ A.T @ b
#print("Solução em lote")
#print (x_lote)

#%%

# Recursivo com inicial em Lote

A0 = np.vstack((A[0], A[1]))
b0 = np.vstack((b[0], b[1]))

P0 = np.linalg.inv(A0.T @ A0)
x0 = P0 @ A0.T @ b0
#print(P0)
#print(x0)

P = P0
x_rec = np.zeros((N+1,2))
e_rec = np.zeros((N,1))

x_rec[0] = x0.T

#print(x_rec[0])

for i in range(0, N):
    h = A[i].reshape(-1,1)
    s = h.T @ P @ h
    g = (P @ h) / (1 + s)
    e_rec[i] = b[i] - h.T @ x_rec[i].reshape(-1,1)

    x_rec[i+1] = x_rec[i] + (g * e_rec[i]).reshape(2)
    P = P - g @ h.T @ P

#print("Solução recursiva com inicialização em lote")
#print(x_rec)

#%%

# Recursivo com inicial fictício

delta = 0.1

A0 = np.sqrt(delta)*np.eye(2)
x0 = np.array([[delta], [delta]])
b0 = A0 @ x0
P0 = np.linalg.inv(A0.T @ A0)

P = P0

x_rec_delta = np.zeros((N+1,2))
e_rec_delta = np.zeros((N,1))

x_rec_delta[0] = x0.T

#print(x_rec_delta[0])

for i in range(0, N):
    h = A[i].reshape(-1,1)
    s = h.T @ P @ h
    g = (P @ h) / (1 + s)
    e_rec_delta[i] = b[i] - h.T @ x_rec_delta[i].reshape(-1,1)

    x_rec_delta[i+1] = x_rec_delta[i] + (g * e_rec_delta[i]).reshape(2)
    P = P - g @ h.T @ P

#print("Solução recursiva com inicialização em lote")
#print(x_rec_delta)

# %%

# Plots gerados pelo Gepeto.

import matplotlib.pyplot as plt

# =========================================================
# Plot dos parâmetros
# =========================================================

k = np.arange(N + 1)

fig, ax = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

# Theta 1
ax[0].axhline(
    theta[0, 0],
    color="black",
    linestyle=":",
    linewidth=2,
    label="Theta 1 real"
)

ax[0].axhline(
    x_lote[0, 0],
    color="red",
    linestyle=":",
    linewidth=2,
    label="Solução em lote"
)

ax[0].plot(
    k,
    x_rec[:, 0],
    label="Inicialização em lote"
)

ax[0].plot(
    k,
    x_rec_delta[:, 0],
    label="Inicialização com delta"
)

ax[0].set_ylabel("Estimativa de theta 1")
ax[0].set_title("Evolução das estimativas dos parâmetros")
ax[0].grid()
ax[0].legend()


# Theta 2
ax[1].axhline(
    theta[0, 1],
    color="black",
    linestyle=":",
    linewidth=2,
    label="Theta 2 real"
)

ax[1].axhline(
    x_lote[1, 0],
    color="red",
    linestyle=":",
    linewidth=2,
    label="Solução em lote"
)

ax[1].plot(
    k,
    x_rec[:, 1],
    label="Inicialização em lote"
)

ax[1].plot(
    k,
    x_rec_delta[:, 1],
    label="Inicialização com delta"
)

ax[1].set_xlabel("Número de amostras")
ax[1].set_ylabel("Estimativa de theta 2")
ax[1].grid()
ax[1].legend()

plt.tight_layout()
plt.show()

#%%

# Plot dos erros dos dois métodos recursivos

k_erro = np.arange(1, N + 1)

plt.figure(figsize=(9, 5))

plt.plot(
    k_erro,
    e_rec[:, 0],
    label="Erro — inicialização em lote"
)

plt.plot(
    k_erro,
    e_rec_delta[:, 0],
    label="Erro — inicialização com delta"
)

plt.axhline(
    0,
    color="black",
    linestyle=":"
)



plt.xlabel("Número de amostras")
plt.ylabel("Erro de predição")
plt.title("Evolução dos erros de predição")
plt.grid()
plt.legend()

plt.tight_layout()
plt.show()
#%%

# Dados com mudança abrupta

import numpy as np

n = 2 # Ordem do sist autorregresivo
N = 50 # N de amostras geradas
theta1 = np.array([[1.4, -0.6]])
theta2 = np.array([[2.4, -1.2]])
h0 = np.array([[0, 1]])
A = np.zeros((N, n))
b = np.zeros((N,1))
A[0] = np.array([[0, 1]])
#print(A[0])
#print(b)

eps = np.random.normal(0, 0.1, size=(N, 1))

b[0] = np.dot(theta1, A[0])
aux = np.array([[b[0][0], 2]])

A[1] = aux

for i in range(0,int(N/2)):
    b[i] = np.dot(theta1, A[i]).item() + eps[i]
    if i < N/2-1:
        A[i+1] = np.array([[b[i][0], A[i][0]]])

for i in range(int(N/2),N):
    b[i] = np.dot(theta2, A[i]).item() + eps[i]
    if i < N-1:
        A[i+1] = np.array([[b[i][0], A[i][0]]])


# Recursivo com inicial aleatório e lambda = 1

delta = 0.1
lambida = 1

A0 = np.sqrt(delta)*np.eye(2)
x0 = np.array([[delta], [delta]])
b0 = A0 @ x0
P0 = np.linalg.inv(A0.T @ A0)

P = P0

x_rec_delta1 = np.zeros((N+1,2))
e_rec_delta1 = np.zeros((N,1))

x_rec_delta1[0] = x0.T

#print(x_rec_delta[0])

for i in range(0, N):
    h = A[i].reshape(-1,1)
    s = h.T @ P @ h
    g = (P @ h) / (lambida + s)
    e_rec_delta1[i] = b[i] - h.T @ x_rec_delta1[i].reshape(-1,1)

    x_rec_delta1[i+1] = x_rec_delta1[i] + (g * e_rec_delta1[i]).reshape(2)
    P = (1/lambida)*P - (1/lambida)* (g @ h.T @ P)

# Recursivo com inicial aleatório e lambda = 0.8

delta = 0.1
lambida = 0.9

A0 = np.sqrt(delta)*np.eye(2)
x0 = np.array([[delta], [delta]])
b0 = A0 @ x0
P0 = np.linalg.inv(A0.T @ A0)

P = P0

x_rec_delta2 = np.zeros((N+1,2))
e_rec_delta2 = np.zeros((N,1))

x_rec_delta2[0] = x0.T

#print(x_rec_delta[0])

for i in range(0, N):
    h = A[i].reshape(-1,1)
    s = h.T @ P @ h
    g = (P @ h) / (lambida + s)
    e_rec_delta2[i] = b[i] - h.T @ x_rec_delta2[i].reshape(-1,1)

    x_rec_delta2[i+1] = x_rec_delta2[i] + (g * e_rec_delta2[i]).reshape(2)
    P = (1/lambida)*P - (1/lambida)* (g @ h.T @ P)

# Recursivo com inicial aleatório e lambda = 0.7

delta = 0.1
lambida = 0.8

A0 = np.sqrt(delta)*np.eye(2)
x0 = np.array([[delta], [delta]])
b0 = A0 @ x0
P0 = np.linalg.inv(A0.T @ A0)

P = P0

x_rec_delta3 = np.zeros((N+1,2))
e_rec_delta3 = np.zeros((N,1))

x_rec_delta3[0] = x0.T

#print(x_rec_delta[0])

for i in range(0, N):
    h = A[i].reshape(-1,1)
    s = h.T @ P @ h
    g = (P @ h) / (lambida + s)
    e_rec_delta3[i] = b[i] - h.T @ x_rec_delta3[i].reshape(-1,1)

    x_rec_delta3[i+1] = x_rec_delta3[i] + (g * e_rec_delta3[i]).reshape(2)
    P = (1/lambida)*P - (1/lambida)* (g @ h.T @ P)
# %%

# Plots gerados pelo Gepeto

import matplotlib.pyplot as plt

amostras = np.arange(N)

# Solução em lote usando todos os dados
x_lote = np.linalg.inv(A.T @ A) @ A.T @ b

# Valores reais dos parâmetros
theta_real = np.zeros((N, 2))
theta_real[:N//2] = theta1
theta_real[N//2:] = theta2

fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# Primeiro parâmetro
ax[0].step(
    amostras,
    theta_real[:, 0],
    where="post",
    color="black",
    linestyle=":",
    linewidth=2,
    label="Valor real"
)

ax[0].axhline(
    x_lote[0, 0],
    color="red",
    linestyle=":",
    linewidth=2,
    label="Solução em lote"
)

ax[0].plot(
    amostras,
    x_rec_delta1[1:, 0],
    label="Lambda = 1"
)

ax[0].plot(
    amostras,
    x_rec_delta2[1:, 0],
    label="Lambda = 0.9"
)

ax[0].plot(
    amostras,
    x_rec_delta3[1:, 0],
    label="Lambda = 0.8"
)

# Sem label, para não aparecer na legenda
ax[0].axvline(
    N//2,
    color="gray",
    linestyle="--"
)

ax[0].set_ylabel("Primeiro parâmetro")
ax[0].set_title("Rastreamento dos parâmetros")
ax[0].grid()
ax[0].legend()


# Segundo parâmetro
ax[1].step(
    amostras,
    theta_real[:, 1],
    where="post",
    color="black",
    linestyle=":",
    linewidth=2,
    label="Valor real"
)

ax[1].axhline(
    x_lote[1, 0],
    color="red",
    linestyle=":",
    linewidth=2,
    label="Solução em lote"
)

ax[1].plot(
    amostras,
    x_rec_delta1[1:, 1],
    label="Lambda = 1"
)

ax[1].plot(
    amostras,
    x_rec_delta2[1:, 1],
    label="Lambda = 0.9"
)

ax[1].plot(
    amostras,
    x_rec_delta3[1:, 1],
    label="Lambda = 0.8"
)

# Sem label, para não aparecer na legenda
ax[1].axvline(
    N//2,
    color="gray",
    linestyle="--"
)

ax[1].set_xlabel("Amostra")
ax[1].set_ylabel("Segundo parâmetro")
ax[1].grid()
ax[1].legend()

plt.tight_layout()
plt.show()

#%%
# Plot dos erros
plt.figure(figsize=(10, 5))

plt.plot(
    amostras,
    e_rec_delta1[:, 0],
    label="Lambda = 1"
)

plt.plot(
    amostras,
    e_rec_delta2[:, 0],
    label="Lambda = 0.9"
)

plt.plot(
    amostras,
    e_rec_delta3[:, 0],
    label="Lambda = 0.8"
)

plt.axhline(
    0,
    color="black",
    linestyle=":"
)

plt.axvline(
    N//2,
    color="gray",
    linestyle="--",
)

plt.xlabel("Amostra")
plt.ylabel("Erro de predição")
plt.title("Erros de predição")
plt.grid()
plt.legend()
plt.show()
# %%
