# -*- coding: utf-8 -*-
"""
Laboratorul 2 MMSM 1 -*- date: 11/03/26 -*-

"""
import numpy as np
import matplotlib.pyplot as plt

# -- Exercitiul 1 -- 
"""
Sa se rezolve sistemul differential u'=f, unde u'(t) = F (t, u(t)). Unde u(t) 
este un vector avand 2 comp. x(t), y(t), iar F(t, u) = (5*u_0 - 3*u_1 + 8, u_0 + u_1 + 32*t),
unde t este in [0,1], cu conditiile initiale u(0) = (2,0). Vom folosi algoritmul
ALG. RUNGE-KUTTA
"""
def F(t, u):
    #t e scalar, u este vector
    F = np.array([5*u[0] - 3*u[1] + 8, u[0] + u[1] + 32*t])
    return F

a, b = 0, 1
u0 = np.array([0, 2])
n = 200
h = (b - a) / (n - 1)
t = np.linspace(a, b, n)
u = np.zeros((n, 2))
u[0, :] = u0

for k in range(n - 1):
    K1 = h * F(t[k], u[k, :]) # : imi ia toata linia
    K2 = h * F(t[k] + h / 2, u[k, :] + K1 / 2)
    K3 = h * F(t[k] + h / 2, u[k, :] + K2 / 2)
    K4 = h * F(t[k] + h, u[k,:] + K3)
    u[k + 1, :] = u[k, :] + 1 / 6 * (K1 + 2*K2 + 2*K3 + K4)

print(u)
x = u[:, 0]
y = u[:, 1] # imi ia toata coloana    

# reprezentarea in plot
plt.figure(1)
plt.gca()
plt.grid() 
plt.xlabel("x")
plt.ylabel("y")
plt.plot(x, y)

#vedem solutiile    
plt.figure(2)
plt.gca()
plt.grid() 
plt.xlabel("t")
plt.ylabel("x, y")
plt.plot(t, x)
plt.plot(t, y) 


# -- Exercitiul 2 -- 

"""Problema intalnirii"""

v1, v2 = 7, 9

def F(t, x):
    return np.array([
        -v1 - x[0]*v2/np.sqrt(x[0]**2 + x[1]**2),
        -x[1]*v2/np.sqrt(x[0]**2 + x[1]**2)
    ])

x0 = np.array([1, 1])
t0 = 0
h = 0.001
eps = 0.005
n_max = 200

t = np.zeros(n_max)
x = np.zeros((n_max, 2))

t[0] = 0
x[0, :] = x0

for k in range(n_max - 1):
    t[k] = t[0] + k * h

    K1 = h * F(t[k], x[k, :])
    K2 = h * F(t[k] + h/2, x[k, :] + K1/2)
    K3 = h * F(t[k] + h/2, x[k, :] + K2/2)
    K4 = h * F(t[k] + h, x[k, :] + K3)

    if np.sqrt(x[k,0]**2 + x[k,1]**2) <= eps:
        break

    x[k+1, :] = x[k, :] + (K1 + 2*K2 + 2*K3 + K4)/6

x1 = x[:k+1, 0]
x2 = x[:k+1, 1]

X1 = v1 * t[:k+1] + x1
X2 = x2

print(X1,X2)
    
plt.figure(3)
plt.gca()


for i in range(k + 1):
    plt.cla()
    plt.plot(X1[i], X2[i], linestyle = "none", marker="o", markerfacecolor="red", markersize=15)
    plt.plot(v1*t[i], 0, linestyle = "none", marker="o", markerfacecolor="black", markersize=15)
    plt.xlim(-0.2, np.max(X1) + 0.2)
    plt.ylim(-0.2, np.max(X2) + 0.2)
    plt.axhline(y = 0, linewidth = 3)
    plt.axvline(x = 0, linewidth = 3)
    plt.grid() 
    plt.xlabel("X1")
    plt.ylabel("X2")
    plt.title("problema intalnirii")
    plt.pause(0.00001)    
    




