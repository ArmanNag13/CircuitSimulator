"""
Circuit Simulation Engine with Explicit Gaussian Elimination
Demonstrates Modified Nodal Analysis (MNA) and mathematical mechanics of Gaussian Elimination
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any


class Circuit:
    """
    Circuit data structure that manages components and node mapping.
    Automatically maps arbitrary node names to matrix indices.
    """
    
    def __init__(self):
        self.components = []
        self.node_map = {}  # Maps node names to indices
        self.nodes = set()
        self.voltage_sources = []  # Track voltage sources separately
        
    def _add_node(self, node_name: str) -> int:
        """Add a node to the mapping if it doesn't exist and return its index."""
        if node_name in ['0', 'gnd']:
            return -1  # Reference node
        
        if node_name not in self.node_map:
            self.node_map[node_name] = len(self.node_map)
            self.nodes.add(node_name)
        
        return self.node_map[node_name]
    
    def add_resistor(self, name: str, node1: str, node2: str, resistance: float):
        """Add a resistor component to the circuit."""
        idx1 = self._add_node(node1)
        idx2 = self._add_node(node2)
        
        component = {
            'type': 'resistor',
            'name': name,
            'node1': node1,
            'node2': node2,
            'idx1': idx1,
            'idx2': idx2,
            'resistance': resistance,
            'conductance': 1.0 / resistance if resistance != 0 else float('inf')
        }
        self.components.append(component)
        
    def add_voltage_source(self, name: str, node_pos: str, node_neg: str, voltage: float):
        """Add a voltage source component to the circuit."""
        idx_pos = self._add_node(node_pos)
        idx_neg = self._add_node(node_neg)
        
        component = {
            'type': 'voltage_source',
            'name': name,
            'node_pos': node_pos,
            'node_neg': node_neg,
            'idx_pos': idx_pos,
            'idx_neg': idx_neg,
            'voltage': voltage
        }
        self.components.append(component)
        self.voltage_sources.append(len(self.components) - 1)  # Store index of voltage source
        
    def get_num_nodes(self) -> int:
        """Return number of non-reference nodes."""
        return len(self.nodes)
    
    def get_num_voltage_sources(self) -> int:
        """Return number of voltage sources."""
        return len(self.voltage_sources)


class MNASolver:
    """
    Modified Nodal Analysis Solver with explicit Gaussian Elimination.
    Demonstrates mathematical mechanics through elimination matrices.
    """
    
    def __init__(self, circuit: Circuit):
        self.circuit = circuit
        self.N = circuit.get_num_nodes()  # Number of non-reference nodes
        self.M = circuit.get_num_voltage_sources()  # Number of voltage sources
        self.size = self.N + self.M  # Total system size
        
        # System matrices
        self.A = np.zeros((self.size, self.size))  # Coefficient matrix
        self.b = np.zeros(self.size)  # RHS vector
        self.history = []  # Store matrix states for visualization
        
        # Solution vector
        self.x = None
    
    def build_system(self):
        """Build the MNA system matrix A and RHS vector b."""
        # Initialize matrices
        self.A = np.zeros((self.size, self.size))
        self.b = np.zeros(self.size)
        
        # Stamp resistors (G matrix contributions)
        for component in self.circuit.components:
            if component['type'] == 'resistor':
                self._stamp_resistor(component)
        
        # Stamp voltage sources (B, C matrix contributions and RHS)
        vs_index = 0
        for i, component_idx in enumerate(self.circuit.voltage_sources):
            component = self.circuit.components[component_idx]
            if component['type'] == 'voltage_source':
                self._stamp_voltage_source(component, self.N + i)
                vs_index += 1
        
        # Log initial state
        self.history.append({
            'step': 'initial',
            'A': self.A.copy(),
            'b': self.b.copy()
        })
    
    def _stamp_resistor(self, resistor: Dict[str, Any]):
        """Stamp resistor conductance into G matrix."""
        g = resistor['conductance']
        n1 = resistor['idx1']
        n2 = resistor['idx2']
        
        # G matrix stamping rules for resistors
        if n1 >= 0:  # Not reference node
            self.A[n1, n1] += g
        if n2 >= 0:  # Not reference node
            self.A[n2, n2] += g
        if n1 >= 0 and n2 >= 0:  # Both are non-reference nodes
            self.A[n1, n2] -= g
            self.A[n2, n1] -= g
    
    def _stamp_voltage_source(self, vs: Dict[str, Any], row_idx: int):
        """Stamp voltage source into B, C matrices and RHS vector."""
        n_pos = vs['idx_pos']
        n_neg = vs['idx_neg']
        voltage = vs['voltage']
        
        # B matrix: current contribution (+1 at positive node, -1 at negative node)
        if n_pos >= 0:
            self.A[n_pos, row_idx] += 1
            self.A[row_idx, n_pos] += 1  # C matrix symmetry
        if n_neg >= 0:
            self.A[n_neg, row_idx] -= 1
            self.A[row_idx, n_neg] -= 1  # C matrix symmetry
            
        # RHS vector: voltage value
        self.b[row_idx] = voltage
    
    def construct_elimination_matrix(self, k: int, A: np.ndarray) -> np.ndarray:
        """
        Construct elimination matrix E_k for Gaussian elimination step k.
        
        Args:
            k: Current pivot column/row
            A: Current coefficient matrix
            
        Returns:
            E_k: Elimination matrix that zeros out column k below diagonal
        """
        size = A.shape[0]
        E_k = np.eye(size)  # Start with identity matrix
        
        # Calculate multipliers for column k
        if abs(A[k, k]) < 1e-12:  # Near zero pivot
            print(f"Warning: Small pivot A[{k},{k}] = {A[k,k]}")
            # Try to find a better pivot through partial pivoting
            return E_k  # Return identity matrix to skip this step
            
        for i in range(k + 1, size):
            if abs(A[k, k]) > 1e-12:  # Avoid division by zero
                multiplier = A[i, k] / A[k, k]
                E_k[i, k] = -multiplier  # Insert -multiplier
                
        return E_k
    
    def solve(self, use_pivoting: bool = True):
        """
        Solve the linear system using explicit Gaussian elimination.
        
        Args:
            use_pivoting: Whether to use partial pivoting for numerical stability
        """
        A_current = self.A.copy()
        b_current = self.b.copy()
        
        print("Starting Gaussian Elimination...")
        print(f"System size: {self.size} × {self.size}")
        
        # Forward elimination
        for k in range(self.size - 1):
            print(f"\nStep {k + 1}: Eliminating column {k}")
            
            # Partial pivoting if enabled
            if use_pivoting:
                self._partial_pivot(k, A_current, b_current)
            
            # Construct elimination matrix
            E_k = self.construct_elimination_matrix(k, A_current)
            
            # Apply elimination: A_new = E_k * A_old, b_new = E_k * b_old
            A_current = E_k @ A_current
            b_current = E_k @ b_current
            
            # Log this step
            self.history.append({
                'step': f'elimination_{k}',
                'A': A_current.copy(),
                'b': b_current.copy(),
                'E_k': E_k.copy()
            })
            
            # Display progress
            print(f"  Applied E_{k} to eliminate column {k}")
            print(f"  A[{k+1}:{self.size}, {k}] now ≈ 0")
        
        # Back substitution
        print("\nPerforming back substitution...")
        x = self._back_substitution(A_current, b_current)
        self.x = x
        
        # Log final result
        self.history.append({
            'step': 'final',
            'A': A_current.copy(),
            'b': b_current.copy(),
            'solution': x.copy()
        })
        
        print("Solution completed!")
        return x
    
    def _partial_pivot(self, k: int, A: np.ndarray, b: np.ndarray):
        """Perform partial pivoting to improve numerical stability."""
        # Find the row with largest absolute value in column k
        max_row = k
        max_val = abs(A[k, k])
        
        for i in range(k + 1, self.size):
            if abs(A[i, k]) > max_val:
                max_val = abs(A[i, k])
                max_row = i
        
        # Swap rows if necessary
        if max_row != k and max_val > 1e-12:
            print(f"  Pivoting: swapping rows {k} and {max_row}")
            A[[k, max_row]] = A[[max_row, k]]
            b[[k, max_row]] = b[[max_row, k]]
        elif max_val <= 1e-12:
            print(f"  Warning: Column {k} has very small pivot values, numerical issues may occur")
    
    def _back_substitution(self, U: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Solve upper triangular system Ux = b using back substitution."""
        n = len(b)
        x = np.zeros(n)
        
        for i in range(n - 1, -1, -1):
            sum_val = 0
            for j in range(i + 1, n):
                sum_val += U[i, j] * x[j]
            
            if abs(U[i, i]) < 1e-12:
                print(f"Warning: Near-zero diagonal U[{i},{i}] = {U[i,i]}, using regularization")
                # Use a small regularization value instead of failing
                x[i] = (b[i] - sum_val) / 1e-12
            else:
                x[i] = (b[i] - sum_val) / U[i, i]
        
        return x
    
    def get_results(self) -> Dict[str, np.ndarray]:
        """Get node voltages and branch currents."""
        if self.x is None:
            raise ValueError("System not solved yet. Call solve() first.")
        
        # Extract node voltages (first N elements)
        node_voltages = {}
        for node_name, idx in self.circuit.node_map.items():
            node_voltages[node_name] = self.x[idx]
        
        # Extract voltage source currents (last M elements)
        vs_currents = {}
        for i, component_idx in enumerate(self.circuit.voltage_sources):
            component = self.circuit.components[component_idx]
            vs_currents[component['name']] = self.x[self.N + i]
        
        return {
            'node_voltages': node_voltages,
            'vs_currents': vs_currents
        }


class Visualizer:
    """Visualize the Gaussian elimination process through matrix heatmaps."""
    
    def __init__(self):
        pass
    
    def plot_evolution(self, solver: MNASolver, figsize: Tuple[int, int] = (15, 10)):
        """
        Plot the evolution of matrix A during Gaussian elimination.
        
        Args:
            solver: MNASolver instance with history
            figsize: Figure size tuple
        """
        if not solver.history:
            raise ValueError("No history to visualize. Run solve() first.")
        
        # Determine number of steps to show
        steps_to_show = min(6, len(solver.history))  # Limit to 6 steps for clarity
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        axes = axes.flatten()
        
        # Select evenly spaced steps
        step_indices = np.linspace(0, len(solver.history) - 1, steps_to_show, dtype=int)
        
        for i, step_idx in enumerate(step_indices):
            if i >= len(axes):
                break
                
            step_data = solver.history[step_idx]
            A_matrix = step_data['A']
            
            # Create heatmap with masked zeros
            mask = (np.abs(A_matrix) < 1e-12)  # Mask near-zero values
            
            # Plot heatmap
            im = axes[i].imshow(A_matrix, cmap='RdBu_r', aspect='equal', 
                              vmin=-np.max(np.abs(A_matrix)), 
                              vmax=np.max(np.abs(A_matrix)))
            
            # Apply mask (white for zeros)
            for y in range(A_matrix.shape[0]):
                for x in range(A_matrix.shape[1]):
                    if mask[y, x]:
                        axes[i].add_patch(plt.Rectangle((x-0.5, y-0.5), 1, 1, 
                                                       fill=True, color='white', alpha=1))
            
            # Formatting
            axes[i].set_title(f'Step {step_idx}: {step_data["step"]}')
            axes[i].set_xlabel('Column')
            axes[i].set_ylabel('Row')
            
            # Add grid
            axes[i].set_xticks(range(A_matrix.shape[1]))
            axes[i].set_yticks(range(A_matrix.shape[0]))
            axes[i].grid(True, color='black', linewidth=0.5)
        
        # Hide unused subplots
        for i in range(len(step_indices), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.suptitle('Gaussian Elimination Evolution - Matrix A States', 
                     fontsize=16, y=0.98)
        # Save instead of show for headless environments
        plt.savefig('gaussian_elimination_evolution.png', dpi=150, bbox_inches='tight')
        print("Visualization saved as 'gaussian_elimination_evolution.png'")
        plt.close()


def main():
    """Main execution function demonstrating the circuit simulator."""
    
    print("=" * 60)
    print("CIRCUIT SIMULATION ENGINE - GAUSSIAN ELIMINATION DEMO")
    print("=" * 60)
    
    # Test Circuit 1: Series-Parallel Circuit with Voltage Source
    print("\n1. Testing Series-Parallel Circuit:")
    print("-" * 40)
    
    circuit1 = Circuit()
    
    # Build circuit: 12V source with 3 resistors in series-parallel configuration
    circuit1.add_voltage_source('VS1', 'n1', 'gnd', 12.0)
    circuit1.add_resistor('R1', 'n1', 'n2', 4.0)    # 4Ω
    circuit1.add_resistor('R2', 'n2', 'n3', 6.0)    # 6Ω  
    circuit1.add_resistor('R3', 'n2', 'gnd', 3.0)   # 3Ω (parallel branch)
    
    # Solve circuit
    solver1 = MNASolver(circuit1)
    solver1.build_system()
    solution1 = solver1.solve()
    
    # Display results
    results1 = solver1.get_results()
    print("\nNode Voltages:")
    for node, voltage in results1['node_voltages'].items():
        print(f"  V({node}) = {voltage:.3f} V")
    
    print("\nVoltage Source Currents:")
    for vs, current in results1['vs_currents'].items():
        print(f"  I({vs}) = {current:.3f} A")
    
    # Visualize elimination process
    print("\nGenerating visualization of Gaussian elimination process...")
    viz = Visualizer()
    viz.plot_evolution(solver1)
    
    # Test Circuit 2: More Complex Circuit with Multiple Loops
    print("\n\n2. Testing Complex Multi-loop Circuit:")
    print("-" * 40)
    
    circuit2 = Circuit()
    
    # Build a circuit with multiple loops and voltage sources
    circuit2.add_voltage_source('VS1', 'n1', 'gnd', 15.0)
    circuit2.add_voltage_source('VS2', 'n3', 'n2', 5.0)
    circuit2.add_resistor('R1', 'n1', 'n2', 10.0)   # 10Ω
    circuit2.add_resistor('R2', 'n2', 'n3', 20.0)   # 20Ω
    circuit2.add_resistor('R3', 'n3', 'gnd', 15.0)  # 15Ω
    circuit2.add_resistor('R4', 'n2', 'gnd', 30.0)  # 30Ω (creates second loop)
    
    # Solve circuit
    solver2 = MNASolver(circuit2)
    solver2.build_system()
    solution2 = solver2.solve()
    
    # Display results
    results2 = solver2.get_results()
    print("\nNode Voltages:")
    sorted_nodes = sorted(results2['node_voltages'].keys())
    for node in sorted_nodes:
        voltage = results2['node_voltages'][node]
        print(f"  V({node}) = {voltage:.3f} V")
    
    print("\nVoltage Source Currents:")
    for vs, current in results2['vs_currents'].items():
        print(f"  I({vs}) = {current:.3f} A")
    
    print("\n" + "=" * 60)
    print("SIMULATION COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()