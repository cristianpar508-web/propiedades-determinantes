import numpy as np

# ==============================
# FUNCIÓN AUXILIAR
# ==============================

def det(A):
    return round(np.linalg.det(A), 2)

# ==============================
# PROPIEDAD 1: det(I) = 1
# ==============================

print("===== PROPIEDAD 1: det(I)=1 =====")

I1 = np.eye(3)
I2 = np.eye(3)

print(det(I1))
print(det(I2))


# ==============================
# PROPIEDAD 2: MATRIZ CON FILA IGUAL → det=0
# ==============================

print("\n===== PROPIEDAD 2 =====")

A1 = np.array([[1,2,3],[1,2,3],[4,5,6]])
A2 = np.array([[2,3,4],[5,6,7],[5,6,7]])

print(det(A1))
print(det(A2))


# ==============================
# PROPIEDAD 3: FILA DE CEROS → det=0
# ==============================

print("\n===== PROPIEDAD 3 =====")

B1 = np.array([[0,0,0],[1,2,3],[4,5,6]])
B2 = np.array([[1,2,3],[0,0,0],[7,8,9]])

print(det(B1))
print(det(B2))


# ==============================
# PROPIEDAD 4: INTERCAMBIO DE FILAS CAMBIA SIGNO
# ==============================

print("\n===== PROPIEDAD 4 =====")

C1 = np.array([[1,2,3],[4,5,6],[7,8,9]])
C2 = C1[[1,0,2]]  # intercambio filas

print(det(C1))
print(det(C2))


# ==============================
# PROPIEDAD 5: MULTIPLICAR FILA POR k
# ==============================

print("\n===== PROPIEDAD 5 =====")

D1 = np.array([[1,2,3],[4,5,6],[7,8,9]])
D2 = D1.copy()
D2[0] = 3 * D2[0]

print(det(D1))
print(det(D2))


# ==============================
# PROPIEDAD 6: SUMA DE FILAS NO CAMBIA DET
# ==============================

print("\n===== PROPIEDAD 6 =====")

E1 = np.array([[1,2,3],[4,5,6],[7,8,9]])
E2 = E1.copy()
E2[1] = E2[1] + E2[0]

print(det(E1))
print(det(E2))


# ==============================
# PROPIEDAD 7: MATRIZ TRIANGULAR
# ==============================

print("\n===== PROPIEDAD 7 =====")

F1 = np.array([[2,0,0],[1,3,0],[4,5,6]])
F2 = np.array([[1,0,0],[2,2,0],[3,4,3]])

print(det(F1))
print(det(F2))


# ==============================
# PROPIEDAD 8: det(A·B) = det(A)det(B)
# ==============================

print("\n===== PROPIEDAD 8 =====")

A = np.array([[1,2,3],[0,1,4],[5,6,0]])
B = np.array([[2,0,1],[3,1,0],[4,2,1]])

print(det(np.dot(A,B)))
print(det(A)*det(B))


# ==============================
# PROPIEDAD 9: det(Aᵀ) = det(A)
# ==============================

print("\n===== PROPIEDAD 9 =====")

G1 = np.array([[1,2,3],[4,5,6],[7,8,9]])
G2 = G1.T

print(det(G1))
print(det(G2))
