import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.title("Simulación de Entrenamiento de IA")

# =========================
# ESCENARIOS
# =========================
opcion = st.sidebar.selectbox("Seleccionar escenario", 
["Caso Ideal", "Bajo Estrés", "Mal Condicionado"])

if opcion == "Caso Ideal":
    A = np.array([[2,1,1],[1,3,1],[1,1,4]], dtype=float)
    b = np.array([10,13,15], dtype=float)

elif opcion == "Bajo Estrés":
    A = np.array([[200,100,100],[100,300,100],[100,100,400]], dtype=float)
    b = np.array([1000,1300,1500], dtype=float)

else:
    A = np.array([[1,2,3],[1.001,2.001,3.001],[0.999,1.999,2.999]], dtype=float)
    b = np.array([6,6.002,5.998], dtype=float)

# =========================
# EDICIÓN
# =========================
st.subheader("Editar Matriz A")
A = st.data_editor(A, num_rows="fixed")

st.subheader("Editar Vector b")
b = st.data_editor(b.reshape(-1,1), num_rows="fixed").flatten()

# =========================
# CONDICIONAMIENTO
# =========================
cond = np.linalg.cond(A)

if cond < 10:
    st.success("Sistema bien condicionado")
elif cond < 1000:
    st.warning("Sistema moderadamente condicionado")
else:
    st.error("Sistema mal condicionado")

st.write("Número de condición:", cond)

# =========================
# MÉTODOS
# =========================
def jacobi(A, b, it=50):
    x = np.zeros(len(b))
    errores = []
    for _ in range(it):
        x_new = np.zeros_like(x)
        for i in range(len(x)):
            s = sum(A[i][j]*x[j] for j in range(len(x)) if j!=i)
            x_new[i] = (b[i]-s)/A[i][i]
        errores.append(np.linalg.norm(x_new-x))
        x = x_new
    return x, errores

def gauss_seidel(A, b, it=50):
    x = np.zeros(len(b))
    errores = []
    for _ in range(it):
        x_old = x.copy()
        for i in range(len(x)):
            s1 = sum(A[i][j]*x[j] for j in range(i))
            s2 = sum(A[i][j]*x_old[j] for j in range(i+1,len(x)))
            x[i] = (b[i]-s1-s2)/A[i][i]
        errores.append(np.linalg.norm(x-x_old))
    return x, errores

def SOR(A, b, w=1.2, it=50):
    x = np.zeros(len(b))
    errores = []
    for _ in range(it):
        x_old = x.copy()
        for i in range(len(x)):
            s1 = sum(A[i][j]*x[j] for j in range(i))
            s2 = sum(A[i][j]*x_old[j] for j in range(i+1,len(x)))
            x[i] = (1-w)*x_old[i] + (w*(b[i]-s1-s2))/A[i][i]
        errores.append(np.linalg.norm(x-x_old))
    return x, errores

def gradiente_conjugado(A, b, it=50):
    x = np.zeros(len(b))
    r = b - A.dot(x)
    M = np.diag(np.diag(A))
    z = np.linalg.inv(M).dot(r)
    p = z.copy()
    errores = []

    for _ in range(it):
        Ap = A.dot(p)
        alpha = (r.T @ z)/(p.T @ Ap)
        x = x + alpha*p
        r_new = r - alpha*Ap
        z_new = np.linalg.inv(M).dot(r_new)
        beta = (r_new.T @ z_new)/(r.T @ z)
        p = z_new + beta*p
        r = r_new
        z = z_new
        errores.append(np.linalg.norm(r))

    return x, errores

# =========================
# NUEVA FUNCIÓN
# =========================
def analizar_convergencia(errores):
    if errores[-1] > errores[0]:
        return "❌ Diverge"
    elif errores[-1] < 1e-6:
        return "✅ Converge rápido"
    else:
        return "⚠️ Converge lento"

# =========================
# PARÁMETROS
# =========================
st.sidebar.header("Parámetros de entrenamiento")
iteraciones = st.sidebar.slider("Número de iteraciones", 10, 200, 50)
w_sor = st.sidebar.slider("Parámetro w para SOR", 1.0, 2.0, 1.2, 0.05)

# =========================
# EJECUCIÓN
# =========================
if st.button("Ejecutar Métodos"):

    x_j, e_j = jacobi(A, b, it=iteraciones)
    x_gs, e_gs = gauss_seidel(A, b, it=iteraciones)
    x_sor, e_sor = SOR(A, b, w=w_sor, it=iteraciones)
    x_gc, e_gc = gradiente_conjugado(A, b, it=iteraciones)

    try:
        x_exacta = np.linalg.solve(A, b)
        mostrar_exacta = True
    except np.linalg.LinAlgError:
        x_exacta = np.linalg.pinv(A).dot(b)
        mostrar_exacta = False

    st.markdown("### Resultados")
    col1, col2 = st.columns(2)

    with col1:
        st.write("**Jacobi:**", np.round(x_j, 4))
        st.write("**Gauss-Seidel:**", np.round(x_gs, 4))
        st.write("**SOR:**", np.round(x_sor, 4))
        st.write("**Gradiente Conjugado:**", np.round(x_gc, 4))

    with col2:
        if mostrar_exacta:
            st.write("**Solución exacta:**", np.round(x_exacta, 4))
        else:
            st.warning("Matriz singular → usando pseudo-inversa")
            st.write("**Solución aproximada:**", np.round(x_exacta, 4))

    # 🔥 NUEVO: análisis real
    st.markdown("### Análisis de convergencia")
    st.write("Jacobi:", analizar_convergencia(e_j))
    st.write("Gauss-Seidel:", analizar_convergencia(e_gs))
    st.write("SOR:", analizar_convergencia(e_sor))
    st.write("Gradiente Conjugado:", analizar_convergencia(e_gc))

    # 🔥 NUEVO: error final
    st.markdown("### Error final")
    st.write("Jacobi:", e_j[-1])
    st.write("Gauss-Seidel:", e_gs[-1])
    st.write("SOR:", e_sor[-1])
    st.write("Gradiente Conjugado:", e_gc[-1])

    # =========================
    # GRÁFICA
    # =========================
    st.markdown("### Comparación de convergencia")

    fig, ax = plt.subplots()
    ax.plot(e_j, label="Jacobi")
    ax.plot(e_gs, label="Gauss-Seidel")
    ax.plot(e_sor, label="SOR")
    ax.plot(e_gc, label="Gradiente Conjugado")
    ax.set_xlabel("Iteración")
    ax.set_ylabel("Error")
    ax.set_yscale("log")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    st.pyplot(fig)