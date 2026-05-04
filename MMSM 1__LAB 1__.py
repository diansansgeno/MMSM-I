# -*- coding: utf-8 -*-

"""
Laboratorul 1 MMSM 1 -*- date: 25/02/26 -*-
"""

import numpy as np
import matplotlib.pyplot as plt

#definim f cu lambda si intervalul nostru
f = lambda x: x**3 - 7*x**2 + 2*x + 4
a, b = -3, 7
n = 100
#definim procedura cu care calculam
def derivare_numerica(f, a, b, n, metoda):
    x = np.linspace(a, b, n)
    h = (b - a) / (n - 1)
    dy = np.zeros(n)
    for i in range(n):
        if metoda == "DFA":
            dy[i] = (f(x[i] + h) - f(x[i])) / h #diferente finite ascendente  
        elif metoda == "DFD":
            dy[i] = (f(x[i]) - f(x[i] - h)) / h #diferente finite descendente
        elif metoda == "DFC":
            dy[i] = (f(x[i] + h) - f(x[i] - h)) / (2 * h) #diferente finite centrate
        else:
            print("Introduceti una din urmatoarele metode: DFA, DFD sau DFC")
            
    return x, dy

#reprezentarea grafica pentru derivata calculata cu DFA:
plt.figure(1)
plt.gca()
plt.grid() 
plt.xlabel("x")
plt.ylabel("y")
x, dy_dfa = derivare_numerica(f, a, b, n, "DFA")
plt.plot(x, dy_dfa, label="Derivata functiei y=f(x) cu metoda DFA")           
y =  f(x)          
plt.plot(x, y, label="Functia y=f(x)")
plt.legend()

#reprezentarea erorilor pentru ordinul O(h) si O(h^2)
plt.figure(2)
plt.gca()
plt.grid()
plt.xlabel("x")
plt.ylabel("error")
x, dy_dfc= derivare_numerica(f, a, b, n, "DFC")
f_prim = lambda x: 3*x**2 - 14*x + 2
plt.plot(x, np.abs(f_prim(x) - dy_dfa), label="Erroarea cu DFA")
plt.plot(x, np.abs(f_prim(x) - dy_dfc), label="Erroarea cu DFC")
plt.legend()

#reprezentarea errorii doar cu dfc
plt.figure(3)
plt.gca()
plt.grid() 
plt.xlabel("x")
plt.ylabel("error")
plt.plot(x, np.abs(f_prim(x) - dy_dfc), label = "Error with DFC")
plt.legend()


#rezolvarea ecuatiilor diferentiale
a, b = 0, 1
n = 100
x_0 = 1

t = np.linspace(a, b, n)

def euler_explicita(f, a, b, x_0, n):
    t = np.linspace(a, b, n)
    x = np.zeros(n)
    x[0] = x_0
    h = (b - a) / (n - 1)    
    
    for i in range(n-1):
        x[i+1] = x[i] + f(t[i], x[i])*h
    return t,x
    
def euler_implicita_particulara(a, b, x_0, n):
    t = np.linspace(a, b, n)
    x = np.zeros(n)
    x[0] = x_0
    h = (b - a) / (n - 1)    
    
    for i in range(n-1):
        x[i+1] = (t[i+1]*h + x[i]) / (1 + 2*h)
    return t,x  
    
f = lambda t, x: t - 2*x
t, x_explicit = euler_explicita(f, a, b, x_0, n)
t, x_implicit = euler_implicita_particulara(a, b, x_0, n)

plt.figure(1)
plt.gca()
plt.grid()
plt.xlabel("t")
plt.ylabel("x")
plt.plot(t, x_explicit, label="Metoda Euler explicita")
plt.plot(t, x_implicit, label= "Metoda Euler Implicita")
x_sol = lambda t: t/2 - 1/4 + 5/4 * np.exp(-2*t)
plt.plot(t, x_sol(t), label="solutia exacta")
plt.legend()


plt.figure(2)
plt.gca()
plt.grid()
plt.xlabel("t")
plt.ylabel("error")
plt.plot(t, np.abs(x_explicit - x_sol(t)), label="errorarea cu explicita")
plt.plot(t, np.abs(x_implicit - x_sol(t)), label="erroarea cu implicita")
plt.legend()