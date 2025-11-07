import numpy as np
import matplotlib.pyplot as plt
import heapq
import math
import time
import random

# --- 1. CLASES DE NODOS ---
# Usaremos dos tipos de nodos, uno para RRT (continuo) y uno para A* (rejilla)

class RRT_Node:
    """Un nodo para el árbol RRT en espacio continuo (cm)"""
    def __init__(self, x, y, parent=None):
        self.x = x
        self.y = y
        self.parent = parent

class AStar_Node:
    """Un nodo en la cuadrícula para la búsqueda A*"""
    def __init__(self, position, parent=None):
        self.parent = parent
        self.position = position # Tupla (x_idx, y_idx) en la cuadrícula
        self.g = 0
        self.h = 0
        self.f = 0

    def __eq__(self, other):
        return self.position == other.position
    def __lt__(self, other):
        return self.f < other.f
    def __hash__(self):
        return hash(self.position)

# --- 2. FUNCIONES DE PARSEO Y GEOMETRÍA ---

def parse_map_string(map_str_list):
    """
    Convierte el 'dibujo' en un grid de NumPy y encuentra S y G.
    """
    map_str_list.reverse() # Invertir para que y=0 sea abajo
    height = len(map_str_list)
    width = len(map_str_list[0])
    grid = np.zeros((width, height), dtype=np.uint8)
    start_pos = None
    goal_pos = None
    for y, row in enumerate(map_str_list):
        for x, char in enumerate(row):
            if char == 'O':
                grid[x][y] = 1 # 1 = Obstáculo (blanco)
            elif char == 'S':
                start_pos = (x, y)
            elif char == 'G':
                goal_pos = (x, y)
    if start_pos is None or goal_pos is None:
        raise ValueError("El mapa debe contener un 'S' (Inicio) y 'G' (Meta)")
    return grid, start_pos, goal_pos

def get_center_cm(idx_pos, cell_size_cm):
    """Convierte un índice de celda (x, y) a su centro en cm."""
    x_idx, y_idx = idx_pos
    center_x = (x_idx + 0.5) * cell_size_cm
    center_y = (y_idx + 0.5) * cell_size_cm
    return center_x, center_y

def get_grid_index(cm_pos, cell_size_cm):
    """Convierte una coordenada en cm (x, y) al índice de celda (i, j)."""
    x_cm, y_cm = cm_pos
    idx_x = int(x_cm / cell_size_cm)
    idx_y = int(y_cm / cell_size_cm)
    return (idx_x, idx_y)

def euclidean_distance(node1, node2):
    """Calcula la distancia euclidiana entre dos nodos (RRT o A*)."""
    # Funciona para RRT_Node (node.x, node.y) o tuplas A*
    if hasattr(node1, 'x'):
        p1 = (node1.x, node1.y)
    else:
        p1 = node1
        
    if hasattr(node2, 'x'):
        p2 = (node2.x, node2.y)
    else:
        p2 = node2
        
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

# --- 3. ALGORITMO A* (Fase 2) ---
# Esta es una versión NO animada. Se ejecuta de una sola vez.

def heuristic(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def astar_search(grid, start_pos, goal_pos):
    """
    Algoritmo de búsqueda A* (no animado).
    Encuentra el camino desde start_pos (índice) a goal_pos (índice).
    """
    start_node = AStar_Node(start_pos)
    goal_node = AStar_Node(goal_pos)
    open_list = []
    closed_set = set()
    heapq.heappush(open_list, start_node)

    while open_list:
        current_node = heapq.heappop(open_list)
        if current_node.position in closed_set:
            continue
        closed_set.add(current_node.position)

        if current_node == goal_node: # Meta alcanzada
            path = []
            current = current_node
            while current is not None:
                path.append(current.position)
                current = current.parent
            return path[::-1] # Devuelve la ruta de índices

        (cx, cy) = current_node.position
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0: continue 
                neighbor_pos = (cx + dx, cy + dy)
                
                if not (0 <= neighbor_pos[0] < grid.shape[0] and 
                        0 <= neighbor_pos[1] < grid.shape[1]):
                    continue
                if grid[neighbor_pos[0]][neighbor_pos[1]] == 1:
                    continue
                if neighbor_pos in closed_set:
                    continue

                move_cost = 1.414 if dx != 0 and dy != 0 else 1.0
                new_g = current_node.g + move_cost
                new_h = heuristic(neighbor_pos, goal_pos)
                neighbor_node = AStar_Node(neighbor_pos, current_node)
                neighbor_node.g = new_g
                neighbor_node.h = new_h
                neighbor_node.f = new_g + new_h
                heapq.heappush(open_list, neighbor_node)
    return None # No se encontró camino

# --- 4. ALGORITMO RRT (Fase 1) ---

def get_random_node_continuous(world_width_cm, world_height_cm):
    """Genera un punto aleatorio en el espacio continuo."""
    x = random.uniform(0, world_width_cm)
    y = random.uniform(0, world_height_cm)
    return RRT_Node(x, y)

def get_nearest_node(node_list, rnd_node):
    """Encuentra el nodo en el árbol más cercano al nodo aleatorio."""
    min_dist = float('inf')
    nearest = None
    for node in node_list:
        dist = euclidean_distance(node, rnd_node)
        if dist < min_dist:
            min_dist = dist
            nearest = node
    return nearest

def steer(from_node, to_node, step_size_cm):
    """Avanza una distancia 'step_size' desde from_node hacia to_node."""
    dist = euclidean_distance(from_node, to_node)
    if dist < step_size_cm:
        return RRT_Node(to_node.x, to_node.y, parent=from_node)

    # Calcular el nuevo punto
    angle = math.atan2(to_node.y - from_node.y, to_node.x - from_node.x)
    new_x = from_node.x + step_size_cm * math.cos(angle)
    new_y = from_node.y + step_size_cm * math.sin(angle)
    return RRT_Node(new_x, new_y, parent=from_node)

def check_collision(node, grid, cell_size_cm):
    """
    Comprueba si un NODO (en cm) o la LÍNEA desde su padre 
    caen dentro de una celda de obstáculo.
    """
    if node is None:
        return True # Es una colisión

    end_node = node
    start_node = node.parent

    # Si no tiene padre (es el nodo raíz), solo revisa el punto
    if start_node is None:
        idx_x, idx_y = get_grid_index((end_node.x, end_node.y), cell_size_cm)
        if not (0 <= idx_x < grid.shape[0] and 0 <= idx_y < grid.shape[1]):
            return True # Fuera de los límites
        return grid[idx_x][idx_y] == 1 # Choca con obstáculo

    # --- ¡ESTA ES LA LÓGICA NUEVA! ---
    # "Caminar" a lo largo de la línea desde el padre (start) hasta el hijo (end)
    
    p1 = (start_node.x, start_node.y)
    p2 = (end_node.x, end_node.y)
    
    # Calcular la distancia total del rayo
    dist = euclidean_distance(p1, p2)
    
    # Definir una resolución de chequeo. 
    # Revisaremos cada X cm a lo largo de la línea.
    # Un valor más pequeño es más seguro pero más lento. 
    # 1/4 del tamaño de celda es muy seguro.
    check_resolution = cell_size_cm / 4.0 
    
    num_steps = int(dist / check_resolution)
    if num_steps == 0:
        num_steps = 1 # Asegurarse de revisar al menos una vez

    for i in range(num_steps + 1):
        # Obtener el punto intermedio (interpolación lineal)
        t = (i * check_resolution) / dist
        if t > 1.0: t = 1.0 # Asegurarse de no pasarse
        
        inter_x = (1.0 - t) * p1[0] + t * p2[0]
        inter_y = (1.0 - t) * p1[1] + t * p2[1]

        # Convertir ese punto intermedio a un índice de celda
        idx_x, idx_y = get_grid_index((inter_x, inter_y), cell_size_cm)

        # 1. Comprobar si está fuera de los límites
        if not (0 <= idx_x < grid.shape[0] and 0 <= idx_y < grid.shape[1]):
            return True # ¡Colisión! (El rayo se salió del mapa)
        
        # 2. Comprobar si está en un obstáculo
        if grid[idx_x][idx_y] == 1:
            return True # ¡Colisión! (El rayo tocó un obstáculo)
            
    return False # Si el bucle termina, la línea entera es segura.

# --- 5. FUNCIÓN DE DIBUJADO DE ANIMACIÓN ---

def plot_hybrid_frame(grid, cell_size_cm, rrt_node_list, start_cm, goal_cm):
    """Dibuja un fotograma de la animación RRT."""
    
    width_cells, height_cells = grid.shape
    world_width_cm = width_cells * cell_size_cm
    world_height_cm = height_cells * cell_size_cm
    
    # 1. Dibuja el grid (Obstáculos blancos, fondo negro)
    plt.imshow(grid.T, cmap='binary', origin='lower', alpha=0.9, 
               extent=[0, world_width_cm, 0, world_height_cm])

    # 2. Dibuja las líneas del grid
    cell_ticks_x = np.arange(0, world_width_cm + cell_size_cm, cell_size_cm)
    cell_ticks_y = np.arange(0, world_height_cm + cell_size_cm, cell_size_cm)
    plt.xticks(cell_ticks_x)
    plt.yticks(cell_ticks_y)
    plt.grid(True, color='dimgrey', linestyle='--', linewidth=0.5)

    # 3. Dibuja el árbol RRT ("Rayos" verdes)
    for node in rrt_node_list:
        if node.parent:
            plt.plot([node.x, node.parent.x], [node.y, node.parent.y], 
                     "-g", linewidth=1.0, alpha=0.7) 
            
    # 4. Dibuja Inicio y Fin
    plt.plot(start_cm[0], start_cm[1], "xg", markersize=14, markeredgewidth=2, label="Inicio")
    plt.plot(goal_cm[0], goal_cm[1], "xb", markersize=14, markeredgewidth=2, label="Meta")
    
    plt.xlabel("X (cm)"); plt.ylabel("Y (cm)")
    plt.title("Fase 1: Exploración RRT")
    plt.legend(loc='upper right'); plt.axis("equal")
    plt.xlim(0, world_width_cm); plt.ylim(0, world_height_cm)
    
    ax = plt.gca()
    ax.set_facecolor('black')

# --- 6. FUNCIÓN DE DIBUJADO FINAL ---

def plot_final_hybrid_path(grid, cell_size_cm, rrt_path_nodes, astar_path_cm):
    """Dibuja el árbol RRT final y la ruta combinada."""
    
    width_cells, height_cells = grid.shape
    world_width_cm = width_cells * cell_size_cm
    world_height_cm = height_cells * cell_size_cm
    
    # 1. Dibuja el grid (Obstáculos blancos, fondo negro)
    plt.imshow(grid.T, cmap='binary', origin='lower', alpha=0.9,
               extent=[0, world_width_cm, 0, world_height_cm])

    # 2. Dibuja las líneas del grid
    cell_ticks_x = np.arange(0, world_width_cm + cell_size_cm, cell_size_cm)
    cell_ticks_y = np.arange(0, world_height_cm + cell_size_cm, cell_size_cm)
    plt.xticks(cell_ticks_x); plt.yticks(cell_ticks_y)
    plt.grid(True, color='dimgrey', linestyle='--', linewidth=0.5)

    # 3. Dibuja la ruta RRT (parte del camino final)
    rrt_x = [node.x for node in rrt_path_nodes]
    rrt_y = [node.y for node in rrt_path_nodes]
    plt.plot(rrt_x, rrt_y, "o-r", linewidth=2.5, label="Ruta Final (RRT+A*)")
    
    # 4. Dibuja la ruta A* (parte del camino final)
    astar_x = [p[0] for p in astar_path_cm]
    astar_y = [p[1] for p in astar_path_cm]
    plt.plot(astar_x, astar_y, "o-r", linewidth=2.5)
    
    # 5. Conecta las dos rutas
    if rrt_x and astar_x:
        plt.plot([rrt_x[-1], astar_x[0]], [rrt_y[-1], astar_y[0]], "o-r", linewidth=2.5)

    # 6. Dibuja Inicio y Fin
    plt.plot(rrt_x[0], rrt_y[0], "xg", markersize=14, markeredgewidth=2, label="Inicio")
    plt.plot(astar_x[-1], astar_y[-1], "xb", markersize=14, markeredgewidth=2, label="Meta")

    plt.xlabel("X (cm)"); plt.ylabel("Y (cm)")
    plt.title("Ruta Final Híbrida (RRT + A*)")
    plt.legend(); plt.axis("equal")
    plt.xlim(0, world_width_cm); plt.ylim(0, world_height_cm)
    ax = plt.gca()
    ax.set_facecolor('black')
    plt.show()

# ============================================
# Función Principal (Main)
# ============================================

def main():
    
    # --- PARÁMETROS DE SIMULACIÓN ---
    CELL_SIZE_CM = 24.0 # Tu celda de 24cm
    MAX_RRT_ITER = 3000  # Máximo de "rayos" a lanzar
    STEP_SIZE_CM = 30.0  # Longitud de cada "rayo" (ajusta esto)
    GOAL_RADIUS_CM = 60.0 # Radio para activar A* (ajusta esto)

    # ----------------------------------------------------
    #  ¡DIBUJA TU MAPA AQUÍ!
    # ----------------------------------------------------
    MAP_STRING_LIST = [
        "OOOOOOOOOOOOOOOOOOOO",  # y=19
        "O..................O",
        "O..O..........OO...O",
        "O..O.......O..OO...O",
        "O..O.......O..GO...O",
        "O..........OOOOO...O",
        "O....OOOO..........O",
        "O......OOOOOO......O",
        "O..........OO......O",
        "O...............O..O",
        "O..................O",
        "O....O....OO.......O",
        "O...OOO..OOO.......O",
        "O....O....OO.OO....O",
        "O..........OOOO....O",
        "O..................O",
        "O..................O",
        "O..S...............O",
        "O..................O",
        "OOOOOOOOOOOOOOOOOOOO"   # y=0
    ]
    
    # --- 1. INICIALIZACIÓN ---
    try:
        grid, start_pos_idx, goal_pos_idx = parse_map_string(MAP_STRING_LIST)
    except ValueError as e:
        print(f"Error en el mapa: {e}")
        return

    width_cells, height_cells = grid.shape
    world_width_cm = width_cells * CELL_SIZE_CM
    world_height_cm = height_cells * CELL_SIZE_CM

    # Convertir inicio/fin de grid a CM para RRT
    start_cm_coords = get_center_cm(start_pos_idx, CELL_SIZE_CM)
    goal_cm_coords = get_center_cm(goal_pos_idx, CELL_SIZE_CM)

    start_node_rrt = RRT_Node(start_cm_coords[0], start_cm_coords[1])
    goal_node_rrt = RRT_Node(goal_cm_coords[0], goal_cm_coords[1])

    rrt_node_list = [start_node_rrt]
    
    # Preparar animación
    plt.figure(figsize=(12, 12))
    plt.ion() 

    final_rrt_path_nodes = []
    final_astar_path_cm = []
    
    # --- 2. FASE 1: BUCLE RRT ---
    print("Iniciando Fase 1: RRT (lanzando 'rayos')...")
    for i in range(MAX_RRT_ITER):
        
        # 1. Generar nodo aleatorio
        rnd_node = get_random_node_continuous(world_width_cm, world_height_cm)
        
        # 2. Encontrar nodo más cercano en el árbol
        nearest_node = get_nearest_node(rrt_node_list, rnd_node)
        
        # 3. Avanzar (steer)
        new_node = steer(nearest_node, rnd_node, STEP_SIZE_CM)
        
        # 4. Comprobar colisión (con el grid)
        if check_collision(new_node, grid, CELL_SIZE_CM):
            continue # Rayo choca, ignorar
            
        # 5. Añadir el nuevo "rayo" al árbol
        rrt_node_list.append(new_node)
        
        # 6. Dibujar la animación (cada 20 iteraciones)
        if i % 20 == 0:
            plt.clf()
            plot_hybrid_frame(grid, CELL_SIZE_CM, rrt_node_list, start_cm_coords, goal_cm_coords)
            plt.pause(0.01)

        # 7. *** Comprobación Híbrida (La clave) ***
        dist_to_goal = euclidean_distance(new_node, goal_node_rrt)
        
        if dist_to_goal <= GOAL_RADIUS_CM:
            print("\n¡FASE 1 COMPLETADA! Nodo RRT cerca de la meta.")
            print("Iniciando Fase 2: A*...")
            
            # --- 3. FASE 2: BÚSQUEDA A* ---
            
            # Convertir el punto de activación (cm) al índice del grid A*
            astar_start_idx = get_grid_index((new_node.x, new_node.y), CELL_SIZE_CM)
            
            # Comprobar que el inicio de A* no esté en un obstáculo
            if grid[astar_start_idx[0]][astar_start_idx[1]] == 1:
                print("A* no puede empezar en un obstáculo. RRT sigue...")
                continue # El RRT debe seguir buscando

            # Ejecutar A*
            astar_path_indices = astar_search(grid, astar_start_idx, goal_pos_idx)
            
            if astar_path_indices:
                print("¡FASE 2 COMPLETADA! A* encontró un camino.")
                
                # Reconstruir el camino RRT (desde el inicio hasta new_node)
                temp = new_node
                while temp is not None:
                    final_rrt_path_nodes.append(temp)
                    temp = temp.parent
                final_rrt_path_nodes.reverse() # Poner en orden Start -> new_node
                
                # Convertir el camino A* (índices) a CM
                final_astar_path_cm = [get_center_cm(p, CELL_SIZE_CM) for p in astar_path_indices]
                
                break # ¡Éxito! Salir del bucle RRT
            else:
                print("A* no pudo encontrar un camino desde este nodo. RRT sigue...")
                # No se rompe el bucle, el RRT seguirá intentando
                
    # --- 4. FIN DE LA SIMULACIÓN ---
    plt.ioff()
    
    if not final_astar_path_cm:
        print("\nSimulación terminada (máx. iteraciones) pero no se encontró ruta completa.")
        # Mostrar solo el árbol RRT
        plt.figure(figsize=(12, 12))
        plot_hybrid_frame(grid, CELL_SIZE_CM, rrt_node_list, start_cm_coords, goal_cm_coords)
        plt.title("FIN: RRT no pudo conectar con A*")
        plt.show()
    else:
        print("Mostrando ruta final combinada.")
        plt.figure(figsize=(12, 12))
        plot_final_hybrid_path(grid, CELL_SIZE_CM, final_rrt_path_nodes, final_astar_path_cm)

if __name__ == '__main__':
    main()
