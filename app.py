from flask import Flask, render_template, request, redirect, url_for
import sqlite3
import matplotlib.pyplot as plt
import random
import numpy as np
import os

app = Flask(__name__)
DB_NAME = "qc.db"

# ================= DATABASE =================
def get_db():
    return sqlite3.connect(DB_NAME)

def init_db():
    db = get_db()
    db.execute("""
        CREATE TABLE IF NOT EXISTS production (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            batch TEXT,
            bhf REAL,
            friction REAL,
            punch REAL,
            die REAL,
            thickness REAL,
            thinning_pred REAL,
            status TEXT
        )
    """)
    db.commit()
    db.close()

init_db()

# ================= MODEL THINNING =================
def predict_thinning(bhf, mu, rd, rp):
    return (
        0.795
        - 0.000133 * bhf
        + 0.243 * mu
        - 0.00033 * rd
        - 0.00217 * rp
    )

# ================= GENETIC ALGORITHM =================
def genetic_algorithm_optimize(pop_size=30, gens=40):
    pop = [{
        "bhf": random.uniform(500, 3000),
        "mu": random.uniform(0.05, 0.30),
        "die": random.uniform(6, 25),
        "punch": random.uniform(5, 20)
    } for _ in range(pop_size)]

    history = []

    for _ in range(gens):
        scored = sorted(
            [(predict_thinning(p["bhf"], p["mu"], p["die"], p["punch"]), p) for p in pop],
            key=lambda x: x[0]
        )
        history.append(scored[0][0])
        survivors = [s[1] for s in scored[:pop_size // 2]]

        pop = survivors.copy()
        while len(pop) < pop_size:
            p = random.choice(survivors).copy()
            p["bhf"] += random.uniform(-100, 100)
            p["mu"] += random.uniform(-0.02, 0.02)
            p["die"] += random.uniform(-1, 1)
            p["punch"] += random.uniform(-1, 1)
            pop.append(p)

    best = min(pop, key=lambda x: predict_thinning(x["bhf"], x["mu"], x["die"], x["punch"]))

    return {
        **best,
        "thinning": predict_thinning(best["bhf"], best["mu"], best["die"], best["punch"]),
        "history": history
    }

# ================= PSO =================
def pso_optimize(particles=30, gens=40):
    bounds = [(500,3000),(0.05,0.30),(6,25),(5,20)]
    swarm = np.array([[random.uniform(*b) for b in bounds] for _ in range(particles)])
    velocity = np.zeros_like(swarm)

    pbest = swarm.copy()
    pbest_val = np.array([predict_thinning(*x) for x in swarm])
    gbest = pbest[np.argmin(pbest_val)]
    gbest_val = min(pbest_val)

    history = []

    for _ in range(gens):
        for i in range(particles):
            r1, r2 = np.random.rand(4), np.random.rand(4)
            velocity[i] = (
                0.7 * velocity[i]
                + 1.5 * r1 * (pbest[i] - swarm[i])
                + 1.5 * r2 * (gbest - swarm[i])
            )
            swarm[i] += velocity[i]

            for d in range(4):
                swarm[i][d] = np.clip(swarm[i][d], bounds[d][0], bounds[d][1])

            val = predict_thinning(*swarm[i])
            if val < pbest_val[i]:
                pbest[i] = swarm[i]
                pbest_val[i] = val
                if val < gbest_val:
                    gbest = swarm[i]
                    gbest_val = val

        history.append(gbest_val)

    return {
        "bhf": gbest[0],
        "mu": gbest[1],
        "die": gbest[2],
        "punch": gbest[3],
        "thinning": gbest_val,
        "history": history
    }

# ================= ACO =================
def aco_optimize(ants=30, gens=40):
    bounds = [(500,3000),(0.05,0.30),(6,25),(5,20)]
    archive = [np.array([random.uniform(*b) for b in bounds]) for _ in range(5)]

    history = []

    for g in range(gens):
        sigma = 0.3 * (1 - g / gens)
        ants_sol = []

        for _ in range(ants):
            base = random.choice(archive)
            sol = base + np.random.normal(0, sigma, 4)
            for i in range(4):
                sol[i] = np.clip(sol[i], bounds[i][0], bounds[i][1])
            ants_sol.append(sol)

        archive = sorted(archive + ants_sol, key=lambda x: predict_thinning(*x))[:5]
        history.append(predict_thinning(*archive[0]))

    best = archive[0]
    return {
        "bhf": best[0],
        "mu": best[1],
        "die": best[2],
        "punch": best[3],
        "thinning": predict_thinning(*best),
        "history": history
    }

# ================= DASHBOARD =================
@app.route("/")
def dashboard():
    db = get_db()
    rows = db.execute("SELECT * FROM production").fetchall()
    db.close()

    total = len(rows)
    ok_count = sum(1 for r in rows if r[9] == "OK")
    defect = sum(1 for r in rows if r[9] == "NG")
    rate = round(defect / total * 100, 2) if total else 0

    # Grafik thinning
    if total:
        x = range(1, total + 1)
        plt.figure(figsize=(8,4))
        plt.plot(x, [r[7] for r in rows], label="Actual")
        plt.plot(x, [r[8] for r in rows], label="Minimum")
        plt.legend(); plt.grid()
        plt.tight_layout()
        plt.savefig("static/thinning.png")
        plt.close()

    ga = genetic_algorithm_optimize()
    pso = pso_optimize()
    aco = aco_optimize()

    # Grafik konvergensi
    plt.figure(figsize=(8,4))
    plt.plot(ga["history"], label="GA")
    plt.plot(pso["history"], label="PSO")
    plt.plot(aco["history"], label="ACO")
    plt.legend(); plt.grid()
    plt.tight_layout()
    plt.savefig("static/convergence.png")
    plt.close()

    return render_template(
        "dashboard.html",
        total=total,
        ok_count=ok_count,
        defect=defect,
        rate=rate,
        rows=rows,
        ga=ga,
        pso=pso,
        aco=aco
    )

# ================= INPUT =================
@app.route("/input", methods=["GET", "POST"])
def input_data():
    if request.method == "POST":
        d = request.form
        baseline = predict_thinning(
            float(d["bhf"]), float(d["friction"]),
            float(d["die"]), float(d["punch"])
        )
        min_thickness = baseline + 0.15
        actual = float(d["thickness"])
        status = "NG" if actual < min_thickness else "OK"

        db = get_db()
        db.execute("""
            INSERT INTO production
            (date, batch, bhf, friction, punch, die, thickness, thinning_pred, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            d["date"], d["batch"],
            d["bhf"], d["friction"],
            d["punch"], d["die"],
            actual, min_thickness, status
        ))
        db.commit()
        db.close()

        return redirect(url_for("dashboard"))

    return render_template("input.html")

# ================= RESET =================
@app.route("/reset", methods=["POST"])
def reset_data():
    db = get_db()
    db.execute("DELETE FROM production")
    db.commit()
    db.close()

    if os.path.exists("static/thinning.png"):
        os.remove("static/thinning.png")
    if os.path.exists("static/convergence.png"):
        os.remove("static/convergence.png")

    return redirect(url_for("dashboard"))

# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)
