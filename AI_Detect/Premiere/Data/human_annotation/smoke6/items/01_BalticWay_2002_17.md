# 01. BalticWay_2002_17

Category: Number Theory  |  annotate in `annotations/01_BalticWay_2002_17.json`

## Problem

Show that the sequence
$$
\binom{2002}{2002},\binom{2003}{2002},\binom{2004}{2002}, \ldots
$$
considered modulo 2002, is periodic.

## Solution

Define

$$
x_{n}^{k}=\binom{n}{k}
$$
and note that
$$
x_{n+1}^{k}-x_{n}^{k}=\binom{n+1}{k}-\binom{n}{k}=\binom{n}{k-1}=x_{n}^{k-1} .
$$

Let $m$ be any positive integer. We will prove by induction on $k$ that the sequence $\left\{x_{n}^{k}\right\}_{n=k}^{\infty}$ is periodic modulo $m$. For $k=1$ it is obvious that $x_{n}^{k}=n$ is periodic modulo $m$ with period $m$. Therefore it will suffice to show that the following is true: the sequence $\left\{x_{n}\right\}$ is periodic modulo $m$ if its difference sequence, $d_{n}=x_{n+1}-x_{n}$, is periodic modulo $m$.
Furthermore, if $t$ then the period of $\left\{x_{n}\right\}$ is equal to $h t$ where $h$ is the smallest positive integer such that $h\left(x_{t}-x_{0}\right) \equiv 0$ modulo $m$.
Indeed, let $t$ be the period of $\left\{d_{n}\right\}$ and $h$ be the smallest positive integer such that $h\left(x_{t}-x_{0}\right) \equiv 0$ modulo $m$. Then

$$
\begin{aligned}
x_{n+h t} & =x_{0}+\sum_{j=0}^{n+h t-1} d_{j}=x_{0}+\sum_{j=0}^{n-1} d_{j}+h\left(\sum_{j=0}^{t-1} d_{j}\right)= \\
& =x_{n}+h\left(x_{t}-x_{0}\right) \equiv x_{n}(\bmod m)
\end{aligned}
$$

for all $n$, so the sequence $\left\{x_{n}\right\}$ is in fact periodic modulo $m$ (with a period dividing $h t$ ).
