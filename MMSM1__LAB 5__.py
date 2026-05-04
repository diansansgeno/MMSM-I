# -*- coding: utf-8 -*-
"""
Created on Wed Apr 29 09:52:15 2026
@author: Lenovo
"""

import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.integrate import solve_ivp

x1, x2, x3 = sp.symbols('x1, x2, x3', real=True)
a, b, c, M = sp.symbols('a, b, c, M', real=True)

rho = M / (a * b * c)

# I_11
Integrant = rho * (x2**2 + x3**2)
I_11 = sp.integrate(Integrant, (x1, -a/2, a/2), (x2, -b/2, b/2), (x3, -c/2, c/2))
I_11 = sp.simplify(I_11)
print("I_11 =", I_11)

# I_22
Integrant = rho * (x1**2 + x3**2)
I_22 = sp.integrate(Integrant, (x1, -a/2, a/2), (x2, -b/2, b/2), (x3, -c/2, c/2))
I_22 = sp.simplify(I_22)
print("I_22 =", I_22)

# I_33
Integrant = rho * (x2**2 + x1**2)
I_33 = sp.integrate(Integrant, (x1, -a/2, a/2), (x2, -b/2, b/2), (x3, -c/2, c/2))
I_33 = sp.simplify(I_33)
print("I_33 =", I_33)

# Off‑diagonal component (should be zero)
Integrant = -rho * (x1 * x2)
I_12 = sp.integrate(Integrant, (x1, -a/2, a/2), (x2, -b/2, b/2), (x3, -c/2, c/2))
I_12 = sp.simplify(I_12)
print("I_12 =", I_12)

dict_sub = {a: 0.4, b: 0.4, c: 0.4, M: 3}

# Inertia matrix (diagonal)
J = np.array([[float(I_11.subs(dict_sub).evalf()), 0, 0],
              [0, float(I_22.subs(dict_sub).evalf()), 0],
              [0, 0, float(I_33.subs(dict_sub).evalf())]])
print("\nInertia matrix (kg·m²):\n", J)

J1, J2, J3 = J[0,0], J[1,1], J[2,2]
g = 9.82   

def FSystem(t, q):
    omega = q[:3]          # angular velocity in body frame
    x_G   = q[3:6]         # position of centre of mass (inertial)
    v_G   = q[6:9]         # velocity of centre of mass (inertial)
    Q     = q[9:18].reshape((3, 3))   # direction cosine matrix (body → inertial)

    F = np.zeros(18)

    F[0] = (J2 - J3) / J1 * omega[1] * omega[2]
    F[1] = (J3 - J1) / J2 * omega[0] * omega[2]
    F[2] = (J1 - J2) / J3 * omega[0] * omega[1]

    F[3:6] = v_G
    F[6] = 0
    F[7] = 0
    F[8] = -g

    omega_inertial = Q @ omega
    W = np.array([[0, -omega_inertial[2], omega_inertial[1]],
                  [omega_inertial[2], 0, -omega_inertial[0]],
                  [-omega_inertial[1], omega_inertial[0], 0]])
    F[9:18] = (W @ Q).reshape(-1)

    return F

w_0   = [3.0, 3.0, 3.0]        # rad/s
x_G0  = [0.0, 0.0, 0.0]        # m
v_G0  = [4.0, 0.0, 10.0]       # m/s
Q_0   = np.eye(3).reshape(-1)   # initially aligned with inertial frame

q_0 = np.concatenate([w_0, x_G0, v_G0, Q_0])   # state vector of length 18

t_0, t_final = 0.0, 4.0
n = 1000
t_eval = np.linspace(t_0, t_final, n)

sol = solve_ivp(FSystem, (t_0, t_final), q_0, t_eval=t_eval)

x_G = sol.y[3:6, :]      # centre of mass positions (3×n)
Q_all = sol.y[9:18, :]   # DCM elements (9×n)

a_num = dict_sub[a]   # 0.4
b_num = dict_sub[b]   # 0.4
c_num = dict_sub[c]   # 0.4

colturi_local = np.array([
    [-a_num/2, -b_num/2, -c_num/2],
    [ a_num/2, -b_num/2, -c_num/2],
    [ a_num/2,  b_num/2, -c_num/2],
    [-a_num/2,  b_num/2, -c_num/2],
    [-a_num/2, -b_num/2,  c_num/2],
    [ a_num/2, -b_num/2,  c_num/2],
    [ a_num/2,  b_num/2,  c_num/2],
    [-a_num/2,  b_num/2,  c_num/2]
])

faces = [
    [0, 1, 2, 3],   # bottom
    [4, 5, 6, 7],   # top
    [0, 1, 5, 4],   # front
    [2, 3, 7, 6],   # back
    [1, 2, 6, 5],   # right
    [0, 3, 7, 4]    # left
]

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

for frame in range(len(sol.t)):
    ax.cla()
    ax.set_xlim(-4*a_num, 20*a_num)
    ax.set_ylim(-4*b_num, 20*b_num)
    ax.set_zlim(-4*c_num, 10*c_num)
    ax.set_box_aspect([1, 1, 1])
    ax.set_title(f"Time: {sol.t[frame]:.2f} s")

    Qframe = Q_all[:, frame].reshape(3, 3)
    centru = x_G[:, frame]

    colturi_global = (Qframe @ colturi_local.T).T + centru

    poly3d = [[colturi_global[i] for i in face] for face in faces]
    ax.add_collection3d(Poly3DCollection(poly3d, facecolors='lightblue',
                                         linewidths=1, edgecolors='k', alpha=0.6))

    ax.plot(x_G[0, :frame+1], x_G[1, :frame+1], x_G[2, :frame+1],
            color='red', linewidth=2)

    if x_G[2, frame] < 0:
        break

    plt.pause(0.03)

plt.show()