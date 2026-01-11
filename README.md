# Circuit Simulation Engine - Gaussian Elimination Demonstration

## Overview
This Python-based circuit simulation engine demonstrates the mathematical mechanics of Gaussian Elimination in the context of Modified Nodal Analysis (MNA) for circuit solving. The implementation prioritizes mathematical transparency over raw computational speed, making it ideal for educational purposes and academic reporting.

## Key Features

### Mathematical Transparency
- **Explicit Matrix Construction**: Constructs elimination matrices (Eₖ) for each step
- **Step-by-Step Process**: Shows A<sub>new</sub> = Eₖ · A<sub>old</sub> transformations
- **Visual Documentation**: Generates heatmaps showing matrix evolution
- **Manual Implementation**: No reliance on `scipy.linalg.solve` or `numpy.linalg.solve`

### Modified Nodal Analysis (MNA)
- Handles voltage sources through augmented G, B, and C matrices
- Supports arbitrary node naming with automatic index mapping
- Treats ground/reference nodes appropriately
- Implements proper stamping rules for all components

## Architecture

### 1. Circuit Class (Data Structure)
Manages circuit components and node mapping:
```python
circuit = Circuit()
circuit.add_resistor('R1', 'node1', 'node2', resistance_value)
circuit.add_voltage_source('VS1', 'pos_node', 'neg_node', voltage_value)
```

**Key Methods:**
- `add_resistor()`: Adds resistor with automatic node indexing
- `add_voltage_source()`: Adds voltage source with MNA augmentation
- Automatic mapping of arbitrary node names to matrix indices
- Ground node handling ('0' or 'gnd')

### 2. MNASolver Class (Engine)
Implements the core Gaussian elimination algorithm:

**Matrix Construction:**
- Initializes A matrix of size (N + M) × (N + M)
- N = number of non-reference nodes
- M = number of voltage sources
- Stamps components according to MNA rules

**Gaussian Elimination Process:**
1. **Partial Pivoting**: Improves numerical stability
2. **Elimination Matrices**: Constructs Eₖ for each step
3. **Matrix Updates**: Applies A<sub>new</sub> = Eₖ · A<sub>old</sub>
4. **History Tracking**: Logs each matrix state
5. **Back Substitution**: Solves upper triangular system

**Key Methods:**
- `build_system()`: Constructs MNA matrices
- `construct_elimination_matrix(k, A)`: Creates Eₖ matrix
- `solve()`: Executes complete Gaussian elimination
- `get_results()`: Returns node voltages and currents

### 3. Visualizer Class (Output)
Creates educational visualizations:
```python
viz = Visualizer()
viz.plot_evolution(solver)
```

**Features:**
- Heatmap evolution of matrix A during elimination
- Zero-value masking for clear triangular structure visualization
- Step-by-step progression display
- Automatic saving of visualization files

## Usage Examples

### Simple Series-Parallel Circuit
```python
# Create circuit
circuit = Circuit()
circuit.add_voltage_source('VS1', 'n1', 'gnd', 12.0)
circuit.add_resistor('R1', 'n1', 'n2', 4.0)
circuit.add_resistor('R2', 'n2', 'n3', 6.0)
circuit.add_resistor('R3', 'n2', 'gnd', 3.0)

# Solve
solver = MNASolver(circuit)
solver.build_system()
solution = solver.solve()

# View results
results = solver.get_results()
print("Node Voltages:", results['node_voltages'])
print("Source Currents:", results['vs_currents'])

# Visualize process
viz = Visualizer()
viz.plot_evolution(solver)
```

### Multi-loop Circuit with Multiple Sources
```python
circuit = Circuit()
circuit.add_voltage_source('VS1', 'n1', 'gnd', 15.0)
circuit.add_voltage_source('VS2', 'n3', 'n2', 5.0)
circuit.add_resistor('R1', 'n1', 'n2', 10.0)
circuit.add_resistor('R2', 'n2', 'n3', 20.0)
circuit.add_resistor('R3', 'n3', 'gnd', 15.0)
circuit.add_resistor('R4', 'n2', 'gnd', 30.0)
```

## Educational Value

### Mathematical Concepts Demonstrated
1. **Matrix Augmentation**: How MNA extends the basic nodal analysis
2. **Elimination Matrices**: Explicit construction of transformation matrices
3. **Partial Pivoting**: Importance of numerical stability
4. **Forward Elimination**: Systematic zeroing of matrix elements
5. **Back Substitution**: Solving triangular systems

### Learning Outcomes
- Understanding of MNA formulation
- Insight into Gaussian elimination mechanics
- Appreciation for numerical methods in circuit analysis
- Connection between abstract mathematics and practical engineering

## Technical Details

### Dependencies
- `numpy`: Matrix operations and linear algebra
- `matplotlib`: Visualization and plotting
- `seaborn`: Enhanced heatmap styling

### Installation
```bash
pip install numpy matplotlib seaborn
```

### Running the Simulator
```bash
python circuit_simulator.py
```

## Sample Output

The program produces:
1. **Console Output**: Detailed step-by-step elimination process
2. **Numerical Results**: Node voltages and branch currents
3. **Visualization**: `gaussian_elimination_evolution.png` showing matrix transformation

### Example Console Output
```
Starting Gaussian Elimination...
System size: 4 × 4

Step 1: Eliminating column 0
  Pivoting: swapping rows 0 and 3
  Applied E_0 to eliminate column 0
  A[1:4, 0] now ≈ 0

Node Voltages:
  V(n1) = 12.000 V
  V(n2) = 5.143 V
  V(n3) = 5.143 V
```

## Academic Applications

This tool is specifically designed for:
- **Project Reports**: Demonstrating Gaussian elimination mechanics
- **Classroom Teaching**: Visual explanation of MNA and matrix methods
- **Research**: Investigating numerical methods in circuit analysis
- **Self-Study**: Learning circuit theory through computation

The explicit construction of elimination matrices and step-by-step visualization makes abstract mathematical concepts tangible and understandable.

## Customization

The code is easily extensible for:
- Adding new component types (capacitors, inductors)
- Implementing different solution methods
- Creating custom visualizations
- Adding convergence analysis
- Extending to AC analysis (complex numbers)

## Author
Developed for academic demonstration of circuit simulation algorithms with emphasis on mathematical transparency.