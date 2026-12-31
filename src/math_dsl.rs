//! Safe zero-eval bounded float64 mathematical audio DSL compiler (`t -> (l, r)`).
//!
//! Used for exact scientific acoustics (Doppler effect, acoustic beating, standing waves,
//! Fourier series, procedural rain/ocean/wind via deterministic `noise`/`fbm`).

use std::collections::{HashMap, HashSet};

const MAX_TOKENS: usize = 900;
const MAX_DEPTH: usize = 24;
const MAX_STMTS: usize = 48;
const MAX_CODE_LEN: usize = 3200;

pub const SLOT_T: usize = 0;
pub const SLOT_DUR: usize = 1;
pub const SLOT_SR: usize = 2;
pub const SLOT_L: usize = 3;
pub const SLOT_R: usize = 4;

#[derive(Debug, Clone)]
enum Tok {
    Num(f64),
    Id(String),
    Op(String),
    Eof,
}

#[derive(Debug, Clone, Copy)]
enum UnOp {
    Neg,
    Sin,
    Cos,
    Tan,
    Exp,
    Log,
    Abs,
    Sqrt,
    Floor,
    Fract,
    Sign,
    Tanh,
}

#[derive(Debug, Clone, Copy)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Mod,
    Min,
    Max,
    Hypot,
    Atan2,
    Step,
    Noise,
    Fbm,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, Copy)]
enum TerOp {
    Clamp,
    Mix,
    Smoothstep,
}

#[derive(Debug, Clone)]
enum Expr {
    Num(f64),
    Var(usize),
    Un(UnOp, Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Ter(TerOp, Box<Expr>, Box<Expr>, Box<Expr>),
    Cond(Box<Expr>, Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone)]
pub struct Stmt {
    target: Option<usize>,
    expr: Expr,
}

#[derive(Debug, Clone)]
pub struct CompiledAudioDsl {
    pub stmts: Vec<Stmt>,
    pub slot_count: usize,
    pub var_slots: HashMap<String, usize>,
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    if src.len() > MAX_CODE_LEN {
        return Err(format!("Audio DSL exceeds {MAX_CODE_LEN} bytes."));
    }
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut toks = Vec::new();
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == '#' || (c == '/' && i + 1 < bytes.len() && bytes[i + 1] == b'/') {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c.is_ascii_digit() || (c == '.' && i + 1 < bytes.len() && (bytes[i + 1] as char).is_ascii_digit()) {
            let start = i;
            while i < bytes.len() && ((bytes[i] as char).is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                i += 1;
                if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
                    i += 1;
                }
                while i < bytes.len() && (bytes[i] as char).is_ascii_digit() {
                    i += 1;
                }
            }
            let num: f64 = src[start..i]
                .parse()
                .map_err(|_| format!("Invalid number '{}'.", &src[start..i]))?;
            toks.push(Tok::Num(num));
        } else if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < bytes.len() && ((bytes[i] as char).is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(Tok::Id(src[start..i].to_string()));
        } else {
            let two = if i + 1 < bytes.len() { &src[i..i + 2] } else { "" };
            if matches!(two, "**" | "<=" | ">=" | "+=" | "-=" | "*=" | "/=") {
                toks.push(Tok::Op(two.into()));
                i += 2;
            } else if "+-*/()=,;?:<>%".contains(c) {
                toks.push(Tok::Op(c.to_string()));
                i += 1;
            } else {
                return Err(format!("Unsupported character '{c}' in audio DSL."));
            }
        }
        if toks.len() > MAX_TOKENS {
            return Err(format!("Audio DSL token limit ({MAX_TOKENS}) exceeded."));
        }
    }
    toks.push(Tok::Eof);
    Ok(toks)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    depth: usize,
    var_slots: HashMap<String, usize>,
    next_slot: usize,
    /// Variables with a value at this point of the formula.
    known: HashSet<String>,
}

impl Parser {
    fn new(toks: Vec<Tok>) -> Self {
        let mut var_slots = HashMap::new();
        var_slots.insert("t".into(), SLOT_T);
        var_slots.insert("dur".into(), SLOT_DUR);
        var_slots.insert("sr".into(), SLOT_SR);
        var_slots.insert("l".into(), SLOT_L);
        var_slots.insert("r".into(), SLOT_R);
        Self {
            toks,
            pos: 0,
            depth: 0,
            var_slots,
            next_slot: 5,
            known: ["t", "dur", "sr"].map(String::from).into(),
        }
    }

    fn slot_for(&mut self, name: &str) -> Result<usize, String> {
        if let Some(&s) = self.var_slots.get(name) {
            return Ok(s);
        }
        if self.next_slot >= 64 {
            return Err("Audio DSL variable limit (64) exceeded.".into());
        }
        let s = self.next_slot;
        self.next_slot += 1;
        self.var_slots.insert(name.to_string(), s);
        Ok(s)
    }

    /// Reads a variable. One without a value used to count as 0 (a silent track), and
    /// one kept from the sample before was lost every 4096 samples (a click).
    fn read(&mut self, name: &str) -> Result<usize, String> {
        if !self.known.contains(name) {
            return Err(format!(
                "'{name}' has no value yet. Each sample is computed from t alone: give it a value first, and write phases from t, for example sin(tau * 440 * t)."
            ));
        }
        self.slot_for(name)
    }

    fn peek(&self, off: usize) -> &Tok {
        self.toks.get(self.pos + off).unwrap_or(&Tok::Eof)
    }

    fn eat(&mut self) -> Tok {
        let t = self.peek(0).clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn expect_op(&mut self, expected: &str) -> Result<(), String> {
        match self.eat() {
            Tok::Op(ref s) if s == expected => Ok(()),
            other => Err(format!("Expected '{expected}', found {other:?}.")),
        }
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        while !matches!(self.peek(0), Tok::Eof) {
            while matches!(self.peek(0), Tok::Op(s) if s == ";") {
                self.eat();
            }
            if matches!(self.peek(0), Tok::Eof) {
                break;
            }
            let stmt = if let (Tok::Id(name), Tok::Op(op)) = (self.peek(0).clone(), self.peek(1).clone()) {
                if op == "=" {
                    self.eat();
                    self.eat();
                    let expr = self.parse_ternary()?;
                    let slot = self.slot_for(&name)?;
                    self.known.insert(name);
                    Stmt { target: Some(slot), expr }
                } else if matches!(op.as_str(), "+=" | "-=" | "*=" | "/=") {
                    self.eat();
                    self.eat();
                    let rhs = self.parse_ternary()?;
                    let slot = self.read(&name)?;
                    let bin = match op.as_str() {
                        "+=" => BinOp::Add,
                        "-=" => BinOp::Sub,
                        "*=" => BinOp::Mul,
                        _ => BinOp::Div,
                    };
                    Stmt {
                        target: Some(slot),
                        expr: Expr::Bin(bin, Box::new(Expr::Var(slot)), Box::new(rhs)),
                    }
                } else {
                    Stmt { target: None, expr: self.parse_ternary()? }
                }
            } else {
                Stmt { target: None, expr: self.parse_ternary()? }
            };
            stmts.push(stmt);
            if stmts.len() > MAX_STMTS {
                return Err(format!("Audio DSL statement limit ({MAX_STMTS}) exceeded."));
            }
            if matches!(self.peek(0), Tok::Op(s) if s == ";") {
                self.eat();
            }
        }
        if stmts.is_empty() {
            return Err("Empty audio DSL.".into());
        }
        if self.known.contains("L") && !self.known.contains("l") {
            return Err("Write the output channels in lower case: l and r.".into());
        }
        Ok(stmts)
    }

    fn parse_ternary(&mut self) -> Result<Expr, String> {
        let cond = self.parse_cmp()?;
        if matches!(self.peek(0), Tok::Op(s) if s == "?") {
            self.eat();
            let a = self.parse_ternary()?;
            self.expect_op(":")?;
            let b = self.parse_ternary()?;
            return Ok(Expr::Cond(Box::new(cond), Box::new(a), Box::new(b)));
        }
        Ok(cond)
    }

    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let mut node = self.parse_add()?;
        while let Tok::Op(s) = self.peek(0).clone() {
            let op = match s.as_str() {
                "<" => BinOp::Lt,
                "<=" => BinOp::Le,
                ">" => BinOp::Gt,
                ">=" => BinOp::Ge,
                _ => break,
            };
            self.eat();
            let rhs = self.parse_add()?;
            node = Expr::Bin(op, Box::new(node), Box::new(rhs));
        }
        Ok(node)
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut node = self.parse_mul()?;
        while let Tok::Op(s) = self.peek(0).clone() {
            let op = match s.as_str() {
                "+" => BinOp::Add,
                "-" => BinOp::Sub,
                _ => break,
            };
            self.eat();
            let rhs = self.parse_mul()?;
            node = Expr::Bin(op, Box::new(node), Box::new(rhs));
        }
        Ok(node)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut node = self.parse_unary()?;
        while let Tok::Op(s) = self.peek(0).clone() {
            let op = match s.as_str() {
                "*" => BinOp::Mul,
                "/" => BinOp::Div,
                "%" => BinOp::Mod,
                _ => break,
            };
            self.eat();
            let rhs = self.parse_unary()?;
            node = Expr::Bin(op, Box::new(node), Box::new(rhs));
        }
        Ok(node)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            self.depth -= 1;
            return Err("Audio DSL nesting depth exceeded.".into());
        }
        let res = match self.peek(0) {
            Tok::Op(s) if s == "-" => {
                self.eat();
                Ok(Expr::Un(UnOp::Neg, Box::new(self.parse_unary()?)))
            }
            Tok::Op(s) if s == "+" => {
                self.eat();
                self.parse_unary()
            }
            _ => self.parse_pow(),
        };
        self.depth -= 1;
        res
    }

    fn parse_pow(&mut self) -> Result<Expr, String> {
        let base = self.parse_prim()?;
        if matches!(self.peek(0), Tok::Op(s) if s == "**") {
            self.eat();
            let exp = self.parse_unary()?;
            return Ok(Expr::Bin(BinOp::Pow, Box::new(base), Box::new(exp)));
        }
        Ok(base)
    }

    fn parse_prim(&mut self) -> Result<Expr, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            self.depth -= 1;
            return Err("Audio DSL nesting depth exceeded.".into());
        }
        let res = (|| match self.eat() {
            Tok::Num(v) => Ok(Expr::Num(v)),
            Tok::Op(ref s) if s == "(" => {
                let inner = self.parse_ternary()?;
                self.expect_op(")")?;
                Ok(inner)
            }
            Tok::Id(name) => {
                let low = name.to_ascii_lowercase();
                if matches!(self.peek(0), Tok::Op(s) if s == "(") {
                    self.eat();
                    let mut args = Vec::new();
                    if !matches!(self.peek(0), Tok::Op(s) if s == ")") {
                        args.push(self.parse_ternary()?);
                        while matches!(self.peek(0), Tok::Op(s) if s == ",") {
                            self.eat();
                            args.push(self.parse_ternary()?);
                        }
                    }
                    self.expect_op(")")?;
                    return build_call(&low, args);
                }
                match low.as_str() {
                    "pi" => Ok(Expr::Num(std::f64::consts::PI)),
                    "tau" => Ok(Expr::Num(std::f64::consts::TAU)),
                    "e" => Ok(Expr::Num(std::f64::consts::E)),
                    _ => Ok(Expr::Var(self.read(&name)?)),
                }
            }
            other => Err(format!("Unexpected token {other:?} in audio DSL.")),
        })();
        self.depth -= 1;
        res
    }
}

fn build_call(name: &str, mut args: Vec<Expr>) -> Result<Expr, String> {
    if args.len() == 1 {
        let u = match name {
            "sin" => Some(UnOp::Sin),
            "cos" => Some(UnOp::Cos),
            "tan" => Some(UnOp::Tan),
            "exp" => Some(UnOp::Exp),
            "log" => Some(UnOp::Log),
            "abs" => Some(UnOp::Abs),
            "sqrt" => Some(UnOp::Sqrt),
            "floor" => Some(UnOp::Floor),
            "fract" => Some(UnOp::Fract),
            "sign" => Some(UnOp::Sign),
            "tanh" => Some(UnOp::Tanh),
            _ => None,
        };
        if let Some(op) = u {
            return Ok(Expr::Un(op, Box::new(args.remove(0))));
        }
    }
    if args.len() == 2 {
        let b = match name {
            "pow" => Some(BinOp::Pow),
            "mod" => Some(BinOp::Mod),
            "min" => Some(BinOp::Min),
            "max" => Some(BinOp::Max),
            "hypot" => Some(BinOp::Hypot),
            "atan2" => Some(BinOp::Atan2),
            "step" => Some(BinOp::Step),
            "noise" => Some(BinOp::Noise),
            "fbm" => Some(BinOp::Fbm),
            _ => None,
        };
        if let Some(op) = b {
            let a = args.remove(0);
            let b_arg = args.remove(0);
            return Ok(Expr::Bin(op, Box::new(a), Box::new(b_arg)));
        }
    }
    if args.len() == 3 {
        let t = match name {
            "clamp" => Some(TerOp::Clamp),
            "mix" => Some(TerOp::Mix),
            "smoothstep" => Some(TerOp::Smoothstep),
            _ => None,
        };
        if let Some(op) = t {
            let a = args.remove(0);
            let b = args.remove(0);
            let c = args.remove(0);
            return Ok(Expr::Ter(op, Box::new(a), Box::new(b), Box::new(c)));
        }
    }
    Err(format!("Unsupported audio DSL function '{name}' with {} args.", args.len()))
}

#[inline]
fn hash2d(ix: i64, iy: i64) -> f64 {
    let mut n = (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    n = (n ^ (n >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    n ^= n >> 31;
    (((n >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

#[inline]
fn value_noise(x: f64, y: f64) -> f64 {
    let ix = x.floor();
    let iy = y.floor();
    let fx = x - ix;
    let fy = y - iy;
    let u = fx * fx * (3.0 - 2.0 * fx);
    let v = fy * fy * (3.0 - 2.0 * fy);
    let x0 = ix as i64;
    let y0 = iy as i64;
    let a = hash2d(x0, y0);
    let b = hash2d(x0 + 1, y0);
    let c = hash2d(x0, y0 + 1);
    let d = hash2d(x0 + 1, y0 + 1);
    (a + (b - a) * u) + ((c + (d - c) * u) - (a + (b - a) * u)) * v
}

#[inline]
fn fbm_noise(mut x: f64, mut y: f64) -> f64 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    for _ in 0..4 {
        sum += amp * value_noise(x, y);
        x = x * 2.03 + 11.7;
        y = y * 2.01 - 7.3;
        amp *= 0.5;
    }
    sum
}

#[inline]
fn eval_expr(expr: &Expr, env: &[f64]) -> f64 {
    let v = match expr {
        Expr::Num(n) => *n,
        Expr::Var(s) => env[*s],
        Expr::Un(op, a) => {
            let x = eval_expr(a, env);
            match op {
                UnOp::Neg => -x,
                UnOp::Sin => x.sin(),
                UnOp::Cos => x.cos(),
                UnOp::Tan => x.tan().clamp(-100.0, 100.0),
                UnOp::Exp => x.clamp(-60.0, 60.0).exp(),
                UnOp::Log => x.max(1e-12).ln(),
                UnOp::Abs => x.abs(),
                UnOp::Sqrt => x.max(0.0).sqrt(),
                UnOp::Floor => x.floor(),
                UnOp::Fract => x - x.floor(),
                UnOp::Sign => if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 },
                UnOp::Tanh => x.tanh(),
            }
        }
        Expr::Bin(op, a, b) => {
            let x = eval_expr(a, env);
            let y = eval_expr(b, env);
            match op {
                BinOp::Add => x + y,
                BinOp::Sub => x - y,
                BinOp::Mul => x * y,
                BinOp::Div => if y.abs() < 1e-12 { 0.0 } else { x / y },
                BinOp::Pow => x.powf(y),
                BinOp::Mod => if y.abs() < 1e-12 { 0.0 } else { x.rem_euclid(y) },
                BinOp::Min => x.min(y),
                BinOp::Max => x.max(y),
                BinOp::Hypot => x.hypot(y),
                BinOp::Atan2 => x.atan2(y),
                BinOp::Step => if y >= x { 1.0 } else { 0.0 },
                BinOp::Noise => value_noise(x, y),
                BinOp::Fbm => fbm_noise(x, y),
                BinOp::Lt => if x < y { 1.0 } else { 0.0 },
                BinOp::Le => if x <= y { 1.0 } else { 0.0 },
                BinOp::Gt => if x > y { 1.0 } else { 0.0 },
                BinOp::Ge => if x >= y { 1.0 } else { 0.0 },
            }
        }
        Expr::Ter(op, a, b, c) => {
            let x = eval_expr(a, env);
            let y = eval_expr(b, env);
            let z = eval_expr(c, env);
            match op {
                TerOp::Clamp => x.clamp(y.min(z), y.max(z)),
                TerOp::Mix => x + (y - x) * z,
                TerOp::Smoothstep => {
                    let t = if (y - x).abs() < 1e-12 {
                        0.0
                    } else {
                        ((z - x) / (y - x)).clamp(0.0, 1.0)
                    };
                    t * t * (3.0 - 2.0 * t)
                }
            }
        }
        Expr::Cond(c, a, b) => {
            if eval_expr(c, env) > 0.0 {
                eval_expr(a, env)
            } else {
                eval_expr(b, env)
            }
        }
    };
    if v.is_finite() { v } else { 0.0 }
}

pub fn compile_audio_dsl(src: &str) -> Result<CompiledAudioDsl, String> {
    let toks = tokenize(src)?;
    let mut p = Parser::new(toks);
    let stmts = p.parse_program()?;
    Ok(CompiledAudioDsl {
        stmts,
        slot_count: p.next_slot,
        var_slots: p.var_slots,
    })
}

/// Loudest value a formula may give before it is cut.
pub const FORMULA_LIMIT: f64 = 2.0;

/// Left and right, not yet limited to `FORMULA_LIMIT`.
pub fn eval_audio_sample(compiled: &CompiledAudioDsl, env: &mut [f64]) -> (f64, f64) {
    env[SLOT_L] = f64::NAN;
    env[SLOT_R] = f64::NAN;
    let mut last = 0.0;
    for st in &compiled.stmts {
        last = eval_expr(&st.expr, env);
        if let Some(slot) = st.target {
            env[slot] = last;
        }
    }
    let l = if env[SLOT_L].is_finite() { env[SLOT_L] } else { last };
    let r = if env[SLOT_R].is_finite() { env[SLOT_R] } else { l };
    (l, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_audio_dsl_sine_and_stereo_channels() {
        let c = compile_audio_dsl("s = sin(tau * 440 * t); l = 0.8 * s; r = 0.4 * s; r *= 0.5").unwrap();
        let mut env = vec![0.0; c.slot_count];
        env[SLOT_T] = 1.0 / (4.0 * 440.0); // quarter cycle -> sin = 1.0
        let (l, r) = eval_audio_sample(&c, &mut env);
        assert!((l - 0.8).abs() < 1e-9);
        assert!((r - 0.2).abs() < 1e-9);
    }
}
