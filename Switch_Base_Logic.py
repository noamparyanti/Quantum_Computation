if __name__ == "__main__":
    # --- פרמטרים גלובליים ---
    L_box = 2.0
    T_switch = 10.0  # הזמן שבו הפוטנציאל מתחלף
    N_states = 50

    # 1. יצירת המערכת הראשונה: בור פוטנציאל
    box = Box(N=N_states, L=L_box, num=5000)

    # מצב התחלתי: מצב היסוד של הבור (n=1)
    c0_box = np.zeros(N_states, dtype=complex)
    c0_box[0] = 1.0

    # 2. הרצת אבולוציה בבור עד T_switch
    cT_box = box.evolve_coeffs(c0_box, T_switch)
    psi_T = box.psi_from_coeffs(cT_box)  # פונקציית הגל ברגע המעבר

    # 3. יצירת המערכת השנייה: אוסילטור הרמוני שמרכזו במרכז הבור
    ho = Harmonic_Osilator(N=N_states, omega=1.5, x_center=L_box / 2, num=5000)


    # פונקציית עזר להטלה (Projection)
    def psi_to_project(x_grid):
        # מחזירה את ערכי psi_T על הגריד של האוסילטור
        return np.interp(x_grid, box.x, psi_T, left=0, right=0)


    # 4. מעבר בסיס: חישוב המקדמים החדשים באוסילטור
    c0_ho = ho.overlaps_with_state(psi_to_project)
    c0_ho /= np.linalg.norm(c0_ho)  # נרמול חובה

    # 5. אנימציה של ה"חיים החדשים" באוסילטור
    t_after = np.linspace(0, 15.0, 500)


    def V_ho(x): return 0.5 * ho.m * (ho.omega ** 2) * (x - ho.x_center) ** 2


    print(f"Switching systems at T={T_switch}...")
    ho.animate_probability_density(
        c0_ho, t_after,
        V_of_x=V_ho,
        V_scale=0.1,  # כיוונון ויזואלי
        title="Evolution in Harmonic Potential (Post-Box)"
    )