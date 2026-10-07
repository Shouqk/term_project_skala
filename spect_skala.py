import os
import time
import csv
import warnings
import numpy as np
import matplotlib.pyplot as plt
import torch
from pyscf import gto, dft
from skala.pyscf import SkalaKS

# --- Environment and Warning Workarounds ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore", module="huggingface_hub.*")
warnings.filterwarnings("ignore", category=FutureWarning)
torch.set_num_threads(os.cpu_count() or 4)

def extract_constants(r_array, e_array):
    """Fits the PES to a parabola and extracts spectroscopic constants."""
    p = np.polyfit(r_array, e_array, 2)
    a, b, _ = p
    
    R_e = -b / (2 * a)
    
    # Force constant: convert from Hartree/Å^2 to N/m
    k_Nm = 2 * a * 435.9744
    
    # Reduced mass for 12C 16O in kg
    m_C, m_O = 12.0, 15.994915
    mu_kg = ((m_C * m_O) / (m_C + m_O)) * 1.660539e-27
    
    # Vibrational frequency (cm^-1)
    c_cm = 2.99792458e10
    omega_e = (1 / (2 * np.pi * c_cm)) * np.sqrt(k_Nm / mu_kg)
    
    # Rotational constant (cm^-1)
    hbar = 1.0545718e-34
    I_e = mu_kg * (R_e * 1e-10)**2
    B_e = hbar / (4 * np.pi * c_cm * I_e)
    
    return R_e, omega_e, B_e

def run_spectroscopy():
    # Scan symmetric grid from 1.07 Å to 1.19 Å
    distances = np.linspace(1.07, 1.19, 7)
    functionals = ["pbe", "skala-1.1", "b3lyp"]
    
    # Using def2-TZVP for high-accuracy spectroscopic benchmarking
    basis_set = "def2-tzvp" 
    results_raw = {fx: [] for fx in functionals}
    results_rel = {fx: [] for fx in functionals}
    constants = {}
    
    print("Warming up Skala on dummy atom...")
    SkalaKS(gto.M(atom="H 0 0 0", basis="sto-3g", spin=1, verbose=0), xc="skala-1.1").kernel()
    
    # 1. Execute Scan and Log Raw Data
    with open("co_pes_scan.csv", mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Functional", "R (Å)", "Total Energy (Ha)", "Time (s)"])
        
        for fx in functionals:
            print(f"\n--- Scanning CO PES with {fx.upper()} ---")
            for r in distances:
                mol = gto.M(atom=f"C 0 0 0; O 0 0 {r}", basis=basis_set, verbose=0)
                
                start_t = time.perf_counter()
                if "skala" in fx:
                    mf = SkalaKS(mol, xc=fx)
                else:
                    mf = dft.RKS(mol)
                    mf.xc = fx
                
                energy = mf.kernel()
                elapsed = time.perf_counter() - start_t
                
                results_raw[fx].append(energy)
                writer.writerow([fx, round(r, 3), energy, round(elapsed, 2)])
                f.flush()
                
                print(f"R = {r:.3f} Å | E = {energy:.6f} Ha | Time: {elapsed:.2f} s")
                
            # Extract physics data
            Re, we, Be = extract_constants(distances, results_raw[fx])
            constants[fx] = {"Re": Re, "we": we, "Be": Be}
            
            # Normalize energy for plotting (convert to kcal/mol)
            e_min = min(results_raw[fx])
            results_rel[fx] = [(e - e_min) * 627.509 for e in results_raw[fx]]

    # 2. Write Formatted Spectroscopic Log File
    with open("spectroscopy_summary.txt", "w", encoding="utf-8") as log:
        log.write("CO Spectroscopic Constants Assessment\n")
        log.write("=" * 60 + "\n")
        log.write(f"{'Functional':<15}{'R_e (Å)':<15}{'ω_e (cm⁻¹)':<15}{'B_e (cm⁻¹)':<15}\n")
        log.write("-" * 60 + "\n")
        for fx, c in constants.items():
            log.write(f"{fx.upper():<15}{c['Re']:<15.4f}{c['we']:<15.1f}{c['Be']:<15.4f}\n")
        
        # Experimental reference values for standard Carbon Monoxide
        log.write(f"{'EXPERIMENT':<15}{1.1283:<15.4f}{2169.8:<15.1f}{1.9313:<15.4f}\n")
    
    print("\nCalculations complete! Summary written to spectroscopy_summary.txt")

    # 3. Generate Comparative Parabola Plot
    plt.figure(figsize=(9, 6))
    colors = {"pbe": "blue", "skala-1.1": "green", "b3lyp": "red"}
    
    for fx in functionals:
        lbl = f"{fx.upper()} (ω_e={constants[fx]['we']:.0f} cm⁻¹)"
        plt.plot(distances, results_rel[fx], marker='o', color=colors[fx], label=lbl)

    plt.title("Relative Potential Energy Surface of CO", fontsize=14)
    plt.xlabel("Internuclear Distance (Å)", fontsize=12)
    plt.ylabel("Relative Energy ΔE (kcal/mol)", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("co_pes_spectroscopy.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    run_spectroscopy()