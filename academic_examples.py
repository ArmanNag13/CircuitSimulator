"""
Example Usage Script for Academic Projects
Demonstrates how to use the circuit simulator for educational purposes
"""

from circuit_simulator import Circuit, MNASolver, Visualizer
import numpy as np

def demonstrate_basic_concepts():
    """Demonstrate fundamental circuit analysis concepts"""
    print("=== BASIC CIRCUIT ANALYSIS DEMONSTRATION ===\n")
    
    # Simple voltage divider circuit
    circuit = Circuit()
    circuit.add_voltage_source('V1', 'in', 'gnd', 10.0)  # 10V source
    circuit.add_resistor('R1', 'in', 'out', 6.0)         # 6Ω resistor
    circuit.add_resistor('R2', 'out', 'gnd', 4.0)        # 4Ω resistor
    
    print("Circuit Description:")
    print("- 10V voltage source connected to series resistors")
    print("- R1 = 6Ω, R2 = 4Ω forming a voltage divider")
    print("- Expected V(out) = 10 × (4/(6+4)) = 4V\n")
    
    # Solve the circuit
    solver = MNASolver(circuit)
    solver.build_system()
    solution = solver.solve()
    
    # Display results
    results = solver.get_results()
    print("Simulation Results:")
    print(f"V(in) = {results['node_voltages']['in']:.3f} V")
    print(f"V(out) = {results['node_voltages']['out']:.3f} V")
    print(f"I(V1) = {results['vs_currents']['V1']:.3f} A")
    
    # Theoretical verification
    v_out_theory = 10.0 * (4.0 / (6.0 + 4.0))
    print(f"\nTheoretical V(out) = {v_out_theory:.3f} V")
    print(f"Error = {abs(results['node_voltages']['out'] - v_out_theory):.6f} V")

def demonstrate_mna_matrix_structure():
    """Show how MNA creates augmented matrices"""
    print("\n=== MNA MATRIX STRUCTURE DEMONSTRATION ===\n")
    
    # Circuit with voltage source (requires MNA)
    circuit = Circuit()
    circuit.add_voltage_source('VS', 'n1', 'gnd', 5.0)
    circuit.add_resistor('R1', 'n1', 'n2', 10.0)
    circuit.add_resistor('R2', 'n2', 'gnd', 20.0)
    
    solver = MNASolver(circuit)
    solver.build_system()
    
    print("MNA Matrix Structure:")
    print(f"System size: {solver.size} × {solver.size}")
    print(f"Nodes: {solver.N}, Voltage Sources: {solver.M}")
    print("\nInitial Matrix A:")
    print(solver.A)
    print("\nRHS Vector b:")
    print(solver.b)

def demonstrate_gaussian_elimination_steps():
    """Show step-by-step Gaussian elimination process"""
    print("\n=== GAUSSIAN ELIMINATION STEP-BY-STEP ===\n")
    
    circuit = Circuit()
    circuit.add_voltage_source('V1', 'n1', 'gnd', 12.0)
    circuit.add_resistor('R1', 'n1', 'n2', 3.0)
    circuit.add_resistor('R2', 'n2', 'gnd', 6.0)
    
    solver = MNASolver(circuit)
    solver.build_system()
    
    print("Initial system matrix:")
    print(solver.A)
    print(f"\nRHS vector: {solver.b}")
    
    # Show manual elimination steps (first step only for brevity)
    print("\n--- Step 1: Eliminate column 0 ---")
    E1 = solver.construct_elimination_matrix(0, solver.A)
    print("Elimination matrix E₁:")
    print(E1)
    
    A_step1 = E1 @ solver.A
    b_step1 = E1 @ solver.b
    print("\nAfter applying E₁:")
    print("New A matrix:")
    print(A_step1)
    print(f"New b vector: {b_step1}")

def create_academic_report_example():
    """Create an example suitable for academic reporting"""
    print("\n=== ACADEMIC REPORT EXAMPLE ===\n")
    
    # Create a circuit suitable for detailed analysis
    circuit = Circuit()
    circuit.add_voltage_source('V1', 'A', 'gnd', 24.0)
    circuit.add_resistor('R1', 'A', 'B', 8.0)
    circuit.add_resistor('R2', 'B', 'C', 12.0)
    circuit.add_resistor('R3', 'C', 'gnd', 6.0)
    circuit.add_resistor('R4', 'B', 'gnd', 4.0)
    
    print("Analyzing complex circuit with multiple paths:")
    print("- 24V source with four resistors in mixed configuration")
    print("- Multiple current paths create interesting matrix structure")
    
    solver = MNASolver(circuit)
    solver.build_system()
    solution = solver.solve()
    
    results = solver.get_results()
    
    print(f"\nNode Voltages:")
    for node, voltage in sorted(results['node_voltages'].items()):
        print(f"  V({node}) = {voltage:.3f} V")
    
    print(f"\nSource Current:")
    for source, current in results['vs_currents'].items():
        print(f"  I({source}) = {current:.3f} A")
    
    # Generate visualization for report
    print("\nGenerating visualization for academic report...")
    viz = Visualizer()
    viz.plot_evolution(solver)
    print("Visualization saved for inclusion in academic report")

if __name__ == "__main__":
    print("CIRCUIT SIMULATOR - ACADEMIC EXAMPLES")
    print("=" * 50)
    
    demonstrate_basic_concepts()
    demonstrate_mna_matrix_structure()
    demonstrate_gaussian_elimination_steps()
    create_academic_report_example()
    
    print("\n" + "=" * 50)
    print("ALL EXAMPLES COMPLETED")
    print("Ready for academic use and reporting")