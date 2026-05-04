# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 10:36:20 2026

@author: Lenovo
"""
#Problema rotii
import numpy as np
import matplotlib.pyplot as plt

omega_tilda = 1
R = 10
r = 4
t_0 = 0
omega = R / r * omega_tilda

def Q(t):
    c = np.cos(omega * (t - t_0))
    s = np.sin(omega * (t - t_0))
    q = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    return q

def Q_tilda(t):
    c = np.cos(omega_tilda * (t - t_0))
    s = np.sin(omega_tilda * (t - t_0))
    q_tilda = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return q_tilda

def R_tot(t):
    q = Q(t)
    q_tilda = Q_tilda(t)
    return q_tilda @ q

#Constructia bazelor
#Baza fixa
i_1 = np.array([1, 0, 0])
i_2 = np.array([0, 1, 0])
i_3 = np.array([0, 0, 1])

#Baza i prim
def i_prim(t):
    q_tilda = Q_tilda(t)
    i_prim_1 = q_tilda @ i_1
    i_prim_2 = q_tilda @ i_2
    i_prim_3 = q_tilda @ i_3
    
    return i_prim_1, i_prim_2, i_prim_3
    
#Baza e locala
def e_local(t):
    r_tot = R_tot(t)
    e_1 = r_tot @ i_1
    e_2 = r_tot @ i_2
    e_3 = r_tot @ i_3
    
    return e_1, e_2, e_3

O = np.zeros(3)
A = r * i_3

def centru(t):
    i_prim_1, _, _ = i_prim(t)
    C = A + R * i_prim_1
    
    return C

def P_frontiera(t, theta):
    C = centru(t)
    e_1, e_2, e_3 = e_local(t)
    P = C + r * np.cos(theta) * e_2 + r * np.sin(theta) * e_3
    return P

n_theta = 100
theta = np.linspace(0, 2 * np.pi, n_theta)

n_timp = 200
timp = np.linspace(t_0, 30, n_timp)

x = np.zeros(n_theta)
y = np.zeros(n_theta)
z = np.zeros(n_theta)

plt.figure(figsize = (9, 8))
ax = plt.axes(projection = "3d")
L = R + 3

for t in timp:
    ax.cla()
    
    C = centru(t)
    
    for i in range(len(theta)):
        P = P_frontiera(t, theta[i])
        x[i] = P[0]
        y[i] = P[1]
        z[i] = P[2]
       
    ax.plot3D(x, y, z, lw=3, color='black')
    
    ax.scatter(*O, color='black')
    ax.scatter(*A, color='black')
    ax.scatter(*C, color='black')
    ax.scatter(*P, color='black') 
    
    ax.plot3D([O[0], A[0]], [O[1], A[1]], [O[2], A[2]], color='blue')
    ax.plot3D([A[0], C[0]], [A[1], C[1]], [A[2], C[2]], color='red')
    ax.plot3D([C[0], P[0]], [C[1], P[1]], [C[2], P[2]], color='green')
    
    ax.set_xlim([-L, L])
    ax.set_ylim([-L, L])
    ax.set_zlim([-1, 2*r + 3])
    
    plt.pause(0.05)

plt.show()