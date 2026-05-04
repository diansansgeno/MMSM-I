
"""
Roată care:
1) are axa i1'(t) ce se rotește în jurul lui i3
2) se rotește în jurul propriei axe i1'(t)

Notatii:
    i_i'(t) = Q_tilde(t) i_i
    e_i(t)  = Q(t) i_i'(t)
de unde
    e_i(t) = R_total(t) i_i, cu
    R_total(t) = Q_tilde(t) @ Q_relative(t)

Geometrie:
    OA = r i3
    AC = R i1'(t)
    CP = r cos(phi) e2(t) + r sin(phi) e3(t)

    OP = OA + AC + CP
"""

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# DATE DE INTRARE
# ============================================================
omega1 = 1.0      # joaca rolul lui omega_tilde
R = 10.0          # distanta de la axa fixa la centrul rotii
r = 4.0           # raza rotii
t0 = 0.0          # moment initial

# baza fixa
I1 = np.array([1.0, 0.0, 0.0])
I2 = np.array([0.0, 1.0, 0.0])
I3 = np.array([0.0, 0.0, 1.0])

# viteza unghiulara a rotatiei axei
omega_tilde = omega1

# viteza unghiulara proprie a rotii
# compatibilitate geometrica: R * omega_tilde = r * omega
omega = (R / r) * omega_tilde


# ============================================================
# TENSORUL Q_TILDE
# i_i'(t) = Q_tilde(t) i_i
# rotatie in jurul lui i3
# ============================================================
from scipy.linalg import expm

def Q_tilde_fun(t, t0=0.0):
    tau = t - t0
    c = np.cos(omega_tilde * tau)
    s = np.sin(omega_tilde * tau)
    return np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0]
    ])

    
    
    


# ============================================================
# TENSORUL Q (relativ la baza intermediara)
# e_i(t) = Q(t) i_i'(t)
# rotatie in jurul lui i1'
# ============================================================
def Q_relative_fun(t, t0=0.0):
    tau = t - t0
    c = np.cos(omega * tau)
    s = np.sin(omega * tau)

    # return np.array([
    #     [1.0, 0.0, 0.0],
    #     [0.0, c,  s],
    #     [0.0, -s,   c]
    # ])
    W = np.array([[0, 0, 0],
              [0, 0, omega],
              [0, -omega, 0]])
    return expm((t - t0) * W)


# ============================================================
# ROTATIA TOTALA
# e_i(t) = R_total(t) i_i
# ============================================================
def R_total_fun(t, t0=0.0):
    return Q_tilde_fun(t, t0) @ Q_relative_fun(t, t0)


# ============================================================
# BAZA INTERMEDIARA
# ============================================================
def intermediate_basis(t, t0=0.0):
    Qt = Q_tilde_fun(t, t0)
    i1p = Qt @ I1
    i2p = Qt @ I2
    i3p = Qt @ I3
    return i1p, i2p, i3p


# ============================================================
# BAZA ROTII
# ============================================================
def wheel_basis(t, t0=0.0):
    Rt = R_total_fun(t, t0)
    e1 = Rt @ I1
    e2 = Rt @ I2
    e3 = Rt @ I3
    return e1, e2, e3


# ============================================================
# PUNCTE GEOMETRICE
# ============================================================
def point_A():
    """Punctul A de pe axa fixa Oi3, astfel incat OA = r i3."""
    return r * I3


def center_position(t, t0=0.0):
    """OC = OA + AC = r i3 + R i1'(t)."""
    A = point_A()
    i1p, _, _ = intermediate_basis(t, t0)
    return A + R * i1p


def boundary_point(t, phi, t0=0.0):
    """
    OP = OA + AC + CP
    CP = r cos(phi) e2 + r sin(phi) e3
    """
    C = center_position(t, t0)
    _, e2, e3 = wheel_basis(t, t0)
    return C + r * np.cos(phi) * e2 + r * np.sin(phi) * e3





# ============================================================
# DISCRETIZARE
# ============================================================
phi_vals = np.linspace(0, 2 * np.pi, 220)
T = np.linspace(t0, 10 * np.pi, 260)
x = np.zeros(len(phi_vals))
y = np.zeros(len(phi_vals))

z = np.zeros(len(phi_vals))




# ============================================================
# FIGURA
# ============================================================
fig = plt.figure(figsize=(9, 8))
ax = plt.axes(projection='3d')


# ============================================================
# ANIMATIE
# ============================================================
for t in T:
    ax.cla()

    # puncte si baze
    O = np.zeros(3)
    A = point_A()
    C = center_position(t, t0)
    P = boundary_point(t, 0.0, t0)

    i1p, i2p, i3p = intermediate_basis(t, t0)
    e1, e2, e3 = wheel_basis(t, t0)

    # frontiera rotii
    wheel_pts = np.array([boundary_point(t, phi, t0) for phi in phi_vals])
    for i in range(len(phi_vals)):
        x[i] = boundary_point(t, phi_vals[i], t0)[0]
        y[i] = boundary_point(t, phi_vals[i], t0)[1]
        z[i] = boundary_point(t, phi_vals[i], t0)[2]

    # --------------------------------------------------------
    # ROATA
    # --------------------------------------------------------
    ax.plot3D(x, y, z,
              lw=3, color='black')

    # punct particular P
    ax.plot3D(P[0], P[1], P[2],
              linestyle='None', marker='o', markersize=7, color='black')

    # --------------------------------------------------------
    # PUNCTE O, A, C
    # --------------------------------------------------------
    ax.plot3D([O[0]], [O[1]], [O[2]],
              linestyle='None', marker='o', markersize=5, color='blue')
    ax.plot3D([A[0]], [A[1]], [A[2]],
              linestyle='None', marker='o', markersize=5, color='red')
    ax.plot3D([C[0]], [C[1]], [C[2]],
              linestyle='None', marker='o', markersize=6, color='green')

    # etichete
    ax.text(O[0], O[1], O[2], '  O')
    ax.text(A[0], A[1], A[2], '  A')
    ax.text(C[0], C[1], C[2], '  C')
    ax.text(P[0], P[1], P[2], '  P')

    # --------------------------------------------------------
    # SEGMENTE OA, AC, CP
    # --------------------------------------------------------
    ax.plot3D([O[0], A[0]], [O[1], A[1]], [O[2], A[2]],
              lw=2, color='blue')
    ax.plot3D([A[0], C[0]], [A[1], C[1]], [A[2], C[2]],
              lw=2, color='red')
    ax.plot3D([C[0], P[0]], [C[1], P[1]], [C[2], P[2]],
              lw=2, color='green')



    # --------------------------------------------------------
    # BAZA INTERMEDIARA {i1', i2', i3'}
    # --------------------------------------------------------
    ax.quiver(A[0], A[1], A[2], i1p[0], i1p[1], i1p[2],
              length=3,  lw=2)
    ax.quiver(A[0], A[1], A[2], i2p[0], i2p[1], i2p[2],
              length=3,  lw=2)
    ax.quiver(A[0], A[1], A[2], i3p[0], i3p[1], i3p[2],
              length=3, lw=2)

    ax.text(A[0] + 3 * i1p[0], A[1] + 3 * i1p[1], A[2] + 3 * i1p[2], "  i1'")
    ax.text(A[0] + 3 * i2p[0], A[1] + 3 * i2p[1], A[2] + 3 * i2p[2], "  i2'")
    ax.text(A[0] + 3 * i3p[0], A[1] + 3 * i3p[1], A[2] + 3 * i3p[2], "  i3'")

    # --------------------------------------------------------
    # BAZA ROTII {e1, e2, e3}
    # --------------------------------------------------------
    ax.quiver(C[0], C[1], C[2], e1[0], e1[1], e1[2],
              length=4,  lw=3)
    ax.quiver(C[0], C[1], C[2], e2[0], e2[1], e2[2],
              length=4,lw=3)
    ax.quiver(C[0], C[1], C[2], e3[0], e3[1], e3[2],
              length=4, lw=3)

    ax.text(C[0] + 4 * e1[0], C[1] + 4 * e1[1], C[2] + 4 * e1[2], "  e1")
    ax.text(C[0] + 4 * e2[0], C[1] + 4 * e2[1], C[2] + 4 * e2[2], "  e2")
    ax.text(C[0] + 4 * e3[0], C[1] + 4 * e3[1], C[2] + 4 * e3[2], "  e3")

 
    # --------------------------------------------------------
    # AFISARE
    # --------------------------------------------------------
    ax.set_title(
        f"t = {t:.2f}   |   omega_tilde = {omega_tilde:.2f}   |   omega = {omega:.2f}"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")

    L = R +  3
    ax.set_xlim([-L, L])
    ax.set_ylim([-L, L])
    ax.set_zlim([0, 2*r + 3])


    plt.pause(0.05)

plt.show()