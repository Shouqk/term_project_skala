import os
import time
import numpy as np
import warnings
import torch
from pyscf import gto, dft
from skala.pyscf import SkalaKS

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore")
torch.set_num_threads(os.cpu_count() or 4)

def extract_symmetric_stretch(r_array, e_array):
    """Fits the CO2 symmetric stretch PES and extracts the frequency."""
    p = np.polyfit(r_array, e_array, 2)
    a, b, _ = p
    
    # Effective force constant: Hartree/Angstrom^2 to N/m
    K_eff_Nm = 2 * a * 435.9744
    
    # For a symmetric stretch, the central Carbon doesn't move.
    # The effective mass for this specific mode is the mass of one Oxygen atom.
    m_O = 15.994915
    mu_kg = m_O * 1.660539e-27
    
    # Frequency in cm-1
    c_cm = 2.99792458e10
    omega_e = (1 / (2 * np.pi * c_cm)) * np.sqrt(K_eff_Nm / mu_kg)
    
    return omega_e

def run_co2_stretch():
    # Scan C-O bond from 1.10 Angstrom to 1.22 Angstrom (Experimental Re is ~1.16 A)
    distances = np.linspace(1.10, 1.22, 7)
    functionals = ["pbe", "skala-1.1"]
    
    print("Warming up Skala...")
    SkalaKS(gto.M(atom="H 0 0 0", basis="sto-3g", spin=1, verbose=0), xc="skala-1.1").kernel()
    
    for fx in functionals:
        print(f"\n--- CO2 Symmetric Stretch with {fx.upper()} ---")
        energies = []
        
        for r in distances:
            # Linear CO2 along the Z-axis
            mol = gto.M(atom=f"O 0 0 -{r}; C 0 0 0; O 0 0 {r}", basis="def2-svp", verbose=0)
            
            start_t = time.perf_counter()
            if "skala" in fx:
                mf = SkalaKS(mol, xc=fx)
            else:
                mf = dft.RKS(mol)
                mf.xc = fx
            
            energy = mf.kernel()
            elapsed = time.perf_counter() - start_t
            energies.append(energy)
            
            # Formatting to standard ASCII to prevent Windows UnicodeEncodeErrors
            print(f"R(C-O) = {r:.3f} A | E = {energy:.5f} Ha | Time: {elapsed:.2f} s")
            
        freq = extract_symmetric_stretch(distances, energies)
        print(f">> Calculated Symmetric Stretch Frequency ({fx.upper()}): {freq:.1f} cm-1")

if __name__ == "__main__":
    run_co2_stretch()