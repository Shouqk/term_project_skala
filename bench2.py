import os
import time
import csv
import warnings
import torch
from pyscf import gto, dft
from skala.pyscf import SkalaKS

#  this is a a comment

# --- 1. Environment & Warning Management ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Suppress Hugging Face network warnings
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore", module="huggingface_hub.*")

# Suppress internal PyTorch JIT deprecation warning
warnings.filterwarnings("ignore", category=FutureWarning, module="torch\\.jit.*")
warnings.filterwarnings("ignore", category=FutureWarning) 

# Maximize PyTorch CPU threading to improve tensor evaluation speeds
torch.set_num_threads(os.cpu_count() or 4)

def run_logged_benchmark():
    molecules = {
        "Benzene (C6H6)": """
            C   0.0000   1.3966   0.0000; C   1.2095   0.6983   0.0000; C   1.2095  -0.6983   0.0000
            C   0.0000  -1.3966   0.0000; C  -1.2095  -0.6983   0.0000; C  -1.2095   0.6983   0.0000
            H   0.0000   2.4840   0.0000; H   2.1512   1.2420   0.0000; H   2.1512  -1.2420   0.0000
            H   0.0000  -2.4840   0.0000; H  -2.1512  -1.2420   0.0000; H  -2.1512   1.2420   0.0000
        """,
        "Naphthalene (C10H8)": """
            C  -0.7031  -1.2144   0.0000; C   0.7031  -1.2144   0.0000; C   1.4087   0.0000   0.0000
            C   0.7031   1.2144   0.0000; C  -0.7031   1.2144   0.0000; C  -1.4087   0.0000   0.0000
            C   2.8258   0.0000   0.0000; C   3.5350   1.2227   0.0000; C   2.8258   2.4332   0.0000
            C   1.4168   2.4285   0.0000; H  -1.2396  -2.1593   0.0000; H   1.2396  -2.1593   0.0000
            H  -1.2396   2.1593   0.0000; H  -2.4952   0.0000   0.0000; H   3.3642  -0.9419   0.0000
            H   4.6226   1.2291   0.0000; H   3.3642   3.3751   0.0000; H   0.8804   3.3734   0.0000
        """
    }

    basis_set = "def2-svp"
    functionals = ["pbe", "skala-1.1", "b3lyp"]
    csv_filename = "skala_benchmark_results.csv"

    print("Warming up Skala JIT compiler...")
    mol_dummy = gto.M(atom="H 0 0 0", basis="sto-3g", spin=1, verbose=0)
    SkalaKS(mol_dummy, xc="skala-1.1").kernel()
    print("Warm-up complete. Starting benchmark...\n")

    print(f"{'Molecule':<20} | {'N_basis':<8} | {'Functional':<12} | {'Time (s)':<10} | {'Total E (Ha)'}")
    print("-" * 75)

    # Use UTF-8 encoding for safe data and symbol export
    with open(csv_filename, mode='w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(["Molecule", "N_basis", "Functional", "Time_s", "Total_Energy_Ha"])

        for name, xyz in molecules.items():
            mol = gto.M(atom=xyz, basis=basis_set, verbose=0)
            n_basis = mol.nao
            
            for fx in functionals:
                if "skala" in fx:
                    mf = SkalaKS(mol, xc=fx)
                else:
                    mf = dft.RKS(mol)
                    mf.xc = fx
                
                start = time.perf_counter()
                energy = mf.kernel()
                scf_time = time.perf_counter() - start
                
                # Print output to the terminal interface
                print(f"{name:<20} | {n_basis:<8} | {fx:<12} | {scf_time:<10.2f} | {energy:.4f}")
                
                # Write current result row to the CSV file immediately
                writer.writerow([name, n_basis, fx, round(scf_time, 2), energy])
                file.flush()

    print(f"\nResults successfully written to: {csv_filename}")

if __name__ == "__main__":
    run_logged_benchmark()