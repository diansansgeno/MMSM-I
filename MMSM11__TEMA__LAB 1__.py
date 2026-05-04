# -*- coding: utf-8 -*-
"""
Created on Mon Mar 23 19:42:00 2026

@author: Lenovo

===Tema Lab 1 MMSMI===
Rezolvarea exercitiilor 2, 3, 4, 5, 6, 7, 8, 9, 10
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy as sc
from scipy.integrate import odeint, quad
import sympy as sp

#Exercitiul 2
def DerivNum2(f, a, b, n):
    x = np.linspace(a, b, n)
    h = (b - a) / (n - 1)
    d2y = np.zeros(n-2)  # pentru i = 1,n-2
    for i in range(1, n-1):
        d2y[i-1] = (f(x[i+1]) - 2*f(x[i]) + f(x[i-1])) / h**2
    return x, d2y


f = lambda x: x**3 - 7*x**2 + 2*x + 4
a, b = -3, 7
n = 100

f_pp_exact = lambda x: 6*x - 14

x, d2y = DerivNum2(f, a, b, n)


plt.figure(2)
plt.plot(x[1:-1], f_pp_exact(x[1:-1]), 'b-', label='f\'\'(x) exacta')
plt.plot(x[1:-1], d2y, 'r--', label='f\'\'(x) numerica (centrata)')
plt.xlabel('x')
plt.ylabel('y')
plt.grid(True)
plt.legend()
plt.title('Exercitiul 2: Derivata a II-a')

# Eroarea absoluta
plt.figure(3)
err2 = np.abs(f_pp_exact(x[1:-1]) - d2y)
plt.plot(x[1:-1], err2, 'k-')
plt.xlabel('x')
plt.ylabel('|eroare|')
plt.grid(True)
plt.title('Exercitiul 2: Eroarea derivata a II-a')
plt.show()

# exercitiul 3
a, b = 0, np.pi
n = 100
x = np.linspace(a, b, n)
y = np.sin(x)
dy = np.gradient(y, x)  # aproximarea numerica a derivatei

f_prim_exact = np.cos(x)  # derivata exacta

plt.figure(4)
plt.plot(x, f_prim_exact, 'b-', label="cos(x) (exact)")
plt.plot(x, dy, 'r--', label="np.gradient")
plt.xlabel('x')
plt.ylabel('dy/dx')
plt.grid(True)
plt.legend()
plt.title('Exercitiul 3: Derivata sin(x)')

plt.figure(5)
err3 = np.abs(f_prim_exact - dy)
plt.plot(x, err3, 'k-')
plt.xlabel('x')
plt.ylabel('|eroare|')
plt.grid(True)
plt.title('Exercitiul 3: Eroarea np.gradient')
plt.show()

# exercitiull 4
def Integrare(f, a, b, n, metoda):
    if metoda == 'dreptunghi':
        if (n-1) % 2 != 0:
            raise ValueError("Pentru dreptunghi, n-1 trebuie sa fie par.")
        m = (n-1)//2
        h = (b - a) / (2*m)
        x = np.linspace(a, b, n)
        # sum k=1..m: f(x_{2k-1})
        s = sum(f(x[2*k-1]) for k in range(1, m+1))
        I = 2*h * s
    elif metoda == 'trapez':
        m = n-1
        h = (b - a) / m
        x = np.linspace(a, b, n)
        I = (h/2) * (f(x[0]) + 2*sum(f(x[i]) for i in range(1, n-1)) + f(x[-1]))
    elif metoda == 'Simpson':
        if (n-1) % 2 != 0:
            raise ValueError("Pentru Simpson, n-1 trebuie sa fie par.")
        m = (n-1)//2
        h = (b - a) / (2*m)
        x = np.linspace(a, b, n)
        s = f(x[0]) + f(x[-1]) + 4*sum(f(x[2*k-1]) for k in range(1, m+1)) + 2*sum(f(x[2*k]) for k in range(1, m))
        I = (h/3) * s
    else:
        raise ValueError("Metoda necunoscuta: alege 'dreptunghi', 'trapez' sau 'Simpson'")
    return I

f = lambda x: x**3 - 7*x**2 + 2*x + 4
a, b = -3, 7
n = 101 

# Integrala exacta
def F(x):
    return x**4/4 - 7*x**3/3 + x**2 + 4*x
I_exact = F(b) - F(a)  # =  (7^4/4 - 7*7^3/3 + 7^2 + 4*7) - ((-3)^4/4 - 7*(-3)^3/3 + (-3)^2 + 4*(-3))

I_drept = Integrare(f, a, b, n, 'dreptunghi')
I_trap = Integrare(f, a, b, n, 'trapez')
I_simps = Integrare(f, a, b, n, 'Simpson')

E0 = abs(I_exact - I_drept)
E1 = abs(I_exact - I_trap)
E2 = abs(I_exact - I_simps)

print("\nExercitiul 4:")
print(f"Integrala exacta: {I_exact:.10f}")
print(f"Dreptunghi: {I_drept:.10f}, eroare = {E0:.3e}")
print(f"Trapez:     {I_trap:.10f}, eroare = {E1:.3e}")
print(f"Simpson:    {I_simps:.10f}, eroare = {E2:.3e}")

# Exercitiul 5
x_sym = sp.Symbol('x', real=True)
f_sym = x_sym**3 - 7*x_sym**2 + 2*x_sym + 4

# Derivate
f1_sym = sp.diff(f_sym, x_sym)
f2_sym = sp.diff(f_sym, x_sym, 2)

# cconvertire in functii numerice 
f_num = sp.lambdify(x_sym, f_sym, 'numpy')
f1_num = sp.lambdify(x_sym, f1_sym, 'numpy')
f2_num = sp.lambdify(x_sym, f2_sym, 'numpy')

# discretizare
x_vals = np.linspace(-3, 7, 200)
y_vals = f_num(x_vals)
y1_vals = f1_num(x_vals)
y2_vals = f2_num(x_vals)

plt.figure(6)
plt.plot(x_vals, y_vals, label='f(x)')
plt.plot(x_vals, y1_vals, label="f'(x)")
plt.plot(x_vals, y2_vals, label="f''(x)")
plt.xlabel('x')
plt.ylabel('y')
plt.grid(True)
plt.legend()
plt.title('Exercitiul 5: f(x), f\'(x), f\'\'(x)')

zeros = sp.solve(f_sym, x_sym)            # lista de solutii simbolice
extreme = sp.solve(f1_sym, x_sym)         # puncte critice

zeros_num = [float(z) for z in zeros]
extreme_num = [float(e) for e in extreme]

plt.figure(7)
plt.plot(x_vals, y_vals, 'b-', label='f(x)')
plt.scatter(zeros_num, [f_num(z) for z in zeros_num], color='red', marker='o', label='Zerouri')
plt.scatter(extreme_num, [f_num(e) for e in extreme_num], color='green', marker='s', label='Extreme')
plt.xlabel('x')
plt.ylabel('y')
plt.grid(True)
plt.legend()
plt.title('Exercitiul 5: Zerouri si extreme')
plt.show()

#exeercitiul 6
x_sym, y_sym = sp.symbols('x y', real=True)
eq1 = x_sym**2 + y_sym**2 - 4
eq2 = y_sym - x_sym - 1

sol = sp.solve([eq1, eq2], [x_sym, y_sym], dict=True)
print("\nExercitiul 6:")
print("Punctele de intersectie (exemplu cerc + dreapta):")
for s in sol:
    print(f"x = {s[x_sym]:.4f}, y = {s[y_sym]:.4f}")

#curbe
theta = np.linspace(0, 2*np.pi, 200)
x_cerc = 2 * np.cos(theta)
y_cerc = 2 * np.sin(theta)
x_dreapta = np.linspace(-3, 3, 100)
y_dreapta = x_dreapta + 1

plt.figure(8)
plt.plot(x_cerc, y_cerc, label='x^2+y^2=4')
plt.plot(x_dreapta, y_dreapta, label='y = x+1')
# punctele de int
for s in sol:
    plt.plot(s[x_sym], s[y_sym], 'ro', markersize=8)
plt.xlabel('x')
plt.ylabel('y')
plt.axis('equal')
plt.grid(True)
plt.legend()
plt.title('Exercitiul 6: Intersectia a doua curbe')
plt.show()

"""
Exercițiul 7:
    Consideram problema Cauchy:
        x'(t) = t - 2x(t),x(0) = 1.

    Aplicam metoda Euler implicita:
        x_{k+1} = x_k + h f(t_{k+1}, x_{k+1}),
    unde f(t, x) = t - 2x.

    inlocuind:
        x_{k+1} = x_k + h (t_{k+1} - 2 x_{k+1}).
        
        x_{k+1} + 2h x_{k+1} = x_k + h t_{k+1},
        (1 + 2h) x_{k+1} = x_k + h t_{k+1}.

    Deci:
        x_{k+1} = \frac{x_k + h t_{k+1}}{1 + 2h}.

    Cu condiția inițială x_0 = 1 și t_k = kh, calc succesiv x_1, x_2, ..., x_N.
"""
h = 0.1
t0, x0 = 0, 1
t1 = t0 + h
x1 = (x0 + h * t1) / (1 + 2*h)
print("\nExercitiul 7:")
print(f"h = {h}, x0 = {x0}")
print(f"x1 = {x1:.6f}")
t2 = t1 + h
x2 = (x1 + h * t2) / (1 + 2*h)
print(f"x2 = {x2:.6f}")

# implementarea completa a metodei Euler implicite e in alt ex

#Exercitiul 8
def f_ode(t, x):
    return t - 2*x

# euler explc
def euler_explicit(f, a, b, x0, n):
    t = np.linspace(a, b, n)
    h = (b - a) / (n - 1)
    x = np.zeros(n)
    x[0] = x0
    for i in range(n-1):
        x[i+1] = x[i] + h * f(t[i], x[i])
    return t, x

# formula dedusa
def euler_implicit(a, b, x0, n):
    t = np.linspace(a, b, n)
    h = (b - a) / (n - 1)
    x = np.zeros(n)
    x[0] = x0
    for i in range(n-1):
        x[i+1] = (x[i] + h * t[i+1]) / (1 + 2*h)
    return t, x

a, b = 0, 1
x0 = 1
n = 100

t, x_exp = euler_explicit(f_ode, a, b, x0, n)
t, x_imp = euler_implicit(a, b, x0, n)

def exact_solution(t):
    return t/2 - 1/4 + 5/4 * np.exp(-2*t)

t_exact = np.linspace(a, b, 500)
x_exact = exact_solution(t_exact)

plt.figure(9)
plt.plot(t_exact, x_exact, 'k-', label='Solutia exacta')
plt.plot(t, x_exp, 'b--', label='Euler explicit')
plt.plot(t, x_imp, 'r--', label='Euler implicit')
plt.xlabel('t')
plt.ylabel('x(t)')
plt.grid(True)
plt.legend()
plt.title('Exercitiul 8: Comparatie metode Euler')

plt.figure(10)
err_exp = np.abs(x_exp - exact_solution(t))
err_imp = np.abs(x_imp - exact_solution(t))
plt.plot(t, err_exp, 'b-', label='Eroare Euler explicit')
plt.plot(t, err_imp, 'r-', label='Eroare Euler implicit')
plt.xlabel('t')
plt.ylabel('|eroare|')
plt.grid(True)
plt.legend()
plt.title('Exercitiul 8: Erori absolute')
plt.show()

# Exercitiul 9
def system(u, t):
    x, y = u
    dxdt = 5*x - 3*y + 8
    dydt = x + y + 32*t
    return [dxdt, dydt]

# initial
x0, y0 = 2, 0
u0 = [x0, y0]

# discretizarea
a, b = 0, 1
n = 100
t = np.linspace(a, b, n)

# rez numerica
sol = odeint(system, u0, t)
x_num = sol[:, 0]
y_num = sol[:, 1]

plt.figure(11)
plt.plot(t, x_num, label='x(t)')
plt.plot(t, y_num, label='y(t)')
plt.xlabel('t')
plt.ylabel('valoare')
plt.grid(True)
plt.legend()
plt.title('Exercitiul 9: Solutia sistemului')

plt.figure(12)
plt.plot(x_num, y_num)
plt.xlabel('x(t)')
plt.ylabel('y(t)')
plt.grid(True)
plt.title('Exercitiul 9: Planul fazelor')
plt.show()

# Exercitiul 10
def RungeKutta4(f, a, b, x0, n):
    t = np.linspace(a, b, n)
    h = (b - a) / (n - 1)
    x = np.zeros(n)
    x[0] = x0
    for i in range(n-1):
        K1 = h * f(t[i], x[i])
        K2 = h * f(t[i] + h/2, x[i] + K1/2)
        K3 = h * f(t[i] + h/2, x[i] + K2/2)
        K4 = h * f(t[i] + h, x[i] + K3)
        x[i+1] = x[i] + (K1 + 2*K2 + 2*K3 + K4)/6
    return t, x

# ex 8 remake
t, x_rk4 = RungeKutta4(f_ode, a, b, x0, n)

plt.figure(13)
plt.plot(t_exact, x_exact, 'k-', label='Exact')
plt.plot(t, x_exp, 'b--', label='Euler explicit')
plt.plot(t, x_imp, 'r--', label='Euler implicit')
plt.plot(t, x_rk4, 'g-', label='RK4')
plt.xlabel('t')
plt.ylabel('x(t)')
plt.grid(True)
plt.legend()
plt.title('Exercitiul 10: Comparatie RK4 cu Euler')

plt.figure(14)
err_rk4 = np.abs(x_rk4 - exact_solution(t))
plt.plot(t, err_exp, 'b-', label='Eroare Euler explicit')
plt.plot(t, err_imp, 'r-', label='Eroare Euler implicit')
plt.plot(t, err_rk4, 'g-', label='Eroare RK4')
plt.xlabel('t')
plt.ylabel('|eroare|')
plt.grid(True)
plt.legend()
plt.title('Exercitiul 10: Compararea erorilor')
plt.show()

print("\nToate figurile au fost afisate.")