//! 16×16 perfect maze. Walls live on the edges between cells. The image the
//! model is allowed to see is six values per cell: four wall bits, a query
//! mark, and a goal mark. The label is the first step of the shortest path.

use crate::rng::Rng;

pub const WIDTH: usize = 16;
pub const HEIGHT: usize = 16;
pub const CELLS: usize = WIDTH * HEIGHT;
pub const FEATURES: usize = 6;
pub const SAMPLE_ATTEMPTS: usize = 64;

pub const DIR_NORTH: u8 = 0;
pub const DIR_EAST: u8 = 1;
pub const DIR_SOUTH: u8 = 2;
pub const DIR_WEST: u8 = 3;

const H_EDGES: usize = HEIGHT * (WIDTH - 1);
const V_EDGES: usize = (HEIGHT - 1) * WIDTH;

/// Openings between cells. `h_open[y * 15 + x]` joins `(x, y)` to `(x + 1, y)`.
/// `v_open[y * 16 + x]` joins `(x, y)` to `(x, y + 1)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Maze {
    pub h_open: [bool; H_EDGES],
    pub v_open: [bool; V_EDGES],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sample {
    pub maze: Maze,
    pub query: u16,
    pub goal: u16,
    pub label: u8,
    pub degree: u8,
    pub distance: u16,
}

pub fn generate_sample(rng: &mut Rng) -> Sample {
    for _ in 0..SAMPLE_ATTEMPTS {
        if let Some(sample) = try_sample(rng) {
            return sample;
        }
    }
    panic!("maze generator rejected {SAMPLE_ATTEMPTS} draws in a row");
}

fn try_sample(rng: &mut Rng) -> Option<Sample> {
    let maze = carve_maze(rng);
    let mut junctions = Vec::new();
    for cell in 0..CELLS {
        if degree(&maze, cell) >= 3 {
            junctions.push(cell);
        }
    }
    if junctions.is_empty() {
        return None;
    }
    let query = junctions[rng.index(junctions.len())];
    let dist = distances(&maze, query);
    let mut goals = Vec::new();
    for cell in 0..CELLS {
        if cell != query && dist[cell] >= 12 {
            goals.push(cell);
        }
    }
    if goals.is_empty() {
        return None;
    }
    let goal = goals[rng.index(goals.len())];
    let label = first_step(&maze, query, goal);
    let open = neighbors(&maze, query);
    assert!(
        open.iter().any(|&(_, dir)| dir == label),
        "label steps through a wall"
    );
    Some(Sample {
        degree: open.len() as u8,
        distance: dist[goal],
        maze,
        query: query as u16,
        goal: goal as u16,
        label,
    })
}

fn carve_maze(rng: &mut Rng) -> Maze {
    let mut maze = Maze {
        h_open: [false; H_EDGES],
        v_open: [false; V_EDGES],
    };
    let mut seen = [false; CELLS];
    let mut stack = Vec::with_capacity(CELLS);
    stack.push(0usize);
    seen[0] = true;
    while let Some(&current) = stack.last() {
        let mut nexts = Vec::with_capacity(4);
        for (cell, _) in neighbors_grid(current) {
            if !seen[cell] {
                nexts.push(cell);
            }
        }
        if nexts.is_empty() {
            stack.pop();
            continue;
        }
        let next = nexts[rng.index(nexts.len())];
        open_between(&mut maze, current, next);
        seen[next] = true;
        stack.push(next);
    }
    debug_assert!(seen.iter().all(|&s| s));
    maze
}

fn neighbors_grid(cell: usize) -> Vec<(usize, u8)> {
    let x = cell % WIDTH;
    let y = cell / WIDTH;
    let mut out = Vec::with_capacity(4);
    if y > 0 {
        out.push((cell - WIDTH, DIR_NORTH));
    }
    if x + 1 < WIDTH {
        out.push((cell + 1, DIR_EAST));
    }
    if y + 1 < HEIGHT {
        out.push((cell + WIDTH, DIR_SOUTH));
    }
    if x > 0 {
        out.push((cell - 1, DIR_WEST));
    }
    out
}

fn open_between(maze: &mut Maze, a: usize, b: usize) {
    let (ax, ay) = (a % WIDTH, a / WIDTH);
    let (bx, by) = (b % WIDTH, b / WIDTH);
    if ay == by {
        let x = ax.min(bx);
        maze.h_open[ay * (WIDTH - 1) + x] = true;
    } else {
        let y = ay.min(by);
        maze.v_open[y * WIDTH + ax] = true;
    }
}

pub fn neighbors(maze: &Maze, cell: usize) -> Vec<(usize, u8)> {
    let x = cell % WIDTH;
    let y = cell / WIDTH;
    let mut out = Vec::with_capacity(4);
    if y > 0 && maze.v_open[(y - 1) * WIDTH + x] {
        out.push((cell - WIDTH, DIR_NORTH));
    }
    if x + 1 < WIDTH && maze.h_open[y * (WIDTH - 1) + x] {
        out.push((cell + 1, DIR_EAST));
    }
    if y + 1 < HEIGHT && maze.v_open[y * WIDTH + x] {
        out.push((cell + WIDTH, DIR_SOUTH));
    }
    if x > 0 && maze.h_open[y * (WIDTH - 1) + (x - 1)] {
        out.push((cell - 1, DIR_WEST));
    }
    out
}

fn degree(maze: &Maze, cell: usize) -> usize {
    neighbors(maze, cell).len()
}

fn distances(maze: &Maze, source: usize) -> Vec<u16> {
    let mut dist = vec![u16::MAX; CELLS];
    let mut queue = std::collections::VecDeque::new();
    dist[source] = 0;
    queue.push_back(source);
    while let Some(cell) = queue.pop_front() {
        for (next, _) in neighbors(maze, cell) {
            if dist[next] == u16::MAX {
                dist[next] = dist[cell] + 1;
                queue.push_back(next);
            }
        }
    }
    dist
}

fn first_step(maze: &Maze, source: usize, goal: usize) -> u8 {
    let mut parent = vec![usize::MAX; CELLS];
    let mut queue = std::collections::VecDeque::new();
    parent[source] = source;
    queue.push_back(source);
    while let Some(cell) = queue.pop_front() {
        if cell == goal {
            break;
        }
        for (next, _) in neighbors(maze, cell) {
            if parent[next] == usize::MAX {
                parent[next] = cell;
                queue.push_back(next);
            }
        }
    }
    assert!(parent[goal] != usize::MAX, "goal was not reached");
    let mut cursor = goal;
    let mut previous = parent[cursor];
    while previous != source {
        cursor = previous;
        previous = parent[cursor];
    }
    neighbors(maze, source)
        .into_iter()
        .find(|&(cell, _)| cell == cursor)
        .map(|(_, dir)| dir)
        .expect("first step is a maze edge")
}

/// Six features per cell, row-major: north wall, east wall, south wall,
/// west wall, query, goal. A wall feature is 1 when the edge is closed.
pub fn features(sample: &Sample) -> [u8; CELLS * FEATURES] {
    let mut out = [0u8; CELLS * FEATURES];
    for cell in 0..CELLS {
        let x = cell % WIDTH;
        let y = cell / WIDTH;
        let base = cell * FEATURES;
        let north_wall = y == 0 || !sample.maze.v_open[(y - 1) * WIDTH + x];
        let east_wall = x + 1 == WIDTH || !sample.maze.h_open[y * (WIDTH - 1) + x];
        let south_wall = y + 1 == HEIGHT || !sample.maze.v_open[y * WIDTH + x];
        let west_wall = x == 0 || !sample.maze.h_open[y * (WIDTH - 1) + (x - 1)];
        out[base] = u8::from(north_wall);
        out[base + 1] = u8::from(east_wall);
        out[base + 2] = u8::from(south_wall);
        out[base + 3] = u8::from(west_wall);
        out[base + 4] = u8::from(cell == sample.query as usize);
        out[base + 5] = u8::from(cell == sample.goal as usize);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_obey_the_label_contract() {
        let mut rng = Rng::new(0x71A5);
        for _ in 0..64 {
            let sample = generate_sample(&mut rng);
            assert!(sample.degree >= 3);
            assert!(sample.distance >= 12);
            assert!(sample.label <= DIR_WEST);
            let image = features(&sample);
            let q = sample.query as usize * FEATURES;
            let step_is_open = match sample.label {
                DIR_NORTH => image[q] == 0,
                DIR_EAST => image[q + 1] == 0,
                DIR_SOUTH => image[q + 2] == 0,
                DIR_WEST => image[q + 3] == 0,
                _ => false,
            };
            assert!(step_is_open);
            let marked_query = (0..CELLS).filter(|&c| image[c * FEATURES + 4] == 1).count();
            let marked_goal = (0..CELLS).filter(|&c| image[c * FEATURES + 5] == 1).count();
            assert_eq!(marked_query, 1);
            assert_eq!(marked_goal, 1);
            assert!(image.iter().all(|&v| v <= 1));
        }
    }

    #[test]
    fn the_same_seed_rebuilds_the_same_sample() {
        let once = generate_sample(&mut Rng::new(42));
        let twice = generate_sample(&mut Rng::new(42));
        assert_eq!(once, twice);
    }
}
