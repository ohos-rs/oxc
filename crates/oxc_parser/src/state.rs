use rustc_hash::{FxHashMap, FxHashSet};

use oxc_allocator::{Allocator, ArenaVec};
use oxc_ast::ast::Expression;
use oxc_span::Span;
use oxc_str::IdentHashSet;

use crate::{js::CoverElement, top_level_await::StatementCheckpoint, ts::TypeArgumentLookahead};

/// The initializer and diagnostic span of a shorthand property awaiting cover validation.
pub struct CoverInitializedName<'a> {
    pub span: Span,
    pub initializer: Expression<'a>,
}

pub struct ParserState<'a> {
    /// Positions of `(` tokens whose `( … ) : Type =>` continuation was rejected as an arrow
    /// function, so that enclosing speculation does not try the same return type twice.
    pub not_parenthesized_arrow: FxHashSet<u32>,

    /// Elements of the `CoverParenthesizedExpressionAndArrowParameterList`s being parsed.
    ///
    /// A stack shared by nested cover lists: each list owns the elements above the length it
    /// recorded when it started, and removes them once the token after `)` decides whether
    /// they are arrow function parameters or a parenthesized expression.
    ///
    /// Kept in the arena, like `cover_parenthesized`, so that parsing a small file does not
    /// pay for heap allocations.
    pub cover_elements: ArenaVec<'a, CoverElement<'a>>,

    /// Whether an identifier named `await` was checked where `await` is not reserved.
    /// Tells whether the arguments of `async(…)` have to be parsed again as parameters.
    pub mentions_await: bool,

    /// Number of cover lists whose elements are currently being parsed.
    pub cover_depth: u32,

    /// Start offsets of the expressions directly inside parentheses that were parsed while an
    /// enclosing cover list was still undecided, in source order.
    ///
    /// `([(a)]) => 0` and `([(a) = 1]) => 0` are Syntax Errors, but the parentheses do not
    /// survive in the AST: `ParenthesizedExpression` is omitted without `preserve_parens`,
    /// and assignment targets never keep it.
    /// Like `cover_elements`, each cover list owns the entries above its recorded length.
    pub cover_parenthesized: ArenaVec<'a, u32>,

    /// Zero outside speculative expression type arguments; otherwise their nesting depth.
    pub type_argument_depth: u32,

    /// Allocated only after nested speculation fails or needs delimiter lookahead.
    pub type_argument_lookahead: Option<Box<TypeArgumentLookahead>>,

    /// Temporary storage for `CoverInitializedName` `({ foo = bar })`.
    /// Keyed by `ObjectProperty`'s span.start.
    pub cover_initialized_name: FxHashMap<u32, CoverInitializedName<'a>>,

    /// Trailing comma spans for `ArrayExpression` and `ObjectExpression` ending in a spread.
    /// Used for error reporting when covering a rest assignment target.
    /// Keyed by the expression start and consumed when checked.
    pub trailing_commas: FxHashMap<u32, Span>,

    /// `invalid_assignment` spans of the array, object and assignment expressions directly inside
    /// parentheses that `preserve_parens: false` omits, keyed by the expression start and sorted
    /// by it. Checked when covering a nested assignment target, as in `[([])] = x` and
    /// `[(a = b)] = x`.
    ///
    /// The span is the innermost parentheses around an array or object, or the assignment itself.
    /// The entries inside parentheses are removed when they close, and those of a statement when
    /// it ends: neither can be a nested assignment target anymore.
    pub parenthesized_targets: ArenaVec<'a, (u32, Span)>,

    /// Checkpoints of the top-level statements from the first with an `await` identifier on,
    /// when `sourceType` is `unambiguous` and no module syntax has been found yet.
    ///
    /// See `top_level_await.rs`.
    pub statement_checkpoints: Vec<StatementCheckpoint<'a>>,

    /// Flag to track if an `await` identifier was encountered during statement parsing.
    /// Used to determine if a statement needs to be stored for potential reparsing
    /// in unambiguous mode.
    pub encountered_await_identifier: bool,

    /// Nesting depth for contexts whose enclosing AST is ArkUI DSL.
    ///
    /// ETS is a TypeScript superset, so expression-level ArkUI syntax must not be
    /// enabled for every ETS token stream. This is set only while parsing bodies
    /// that are already known to be ArkUI DSL, such as `struct build()` methods,
    /// ArkUI-decorated functions, and component children.
    pub arkui_dsl_depth: u32,

    /// The next function or arrow function parsed is a configured ArkUI UI callback.
    /// The flag is consumed by the function body parser and restored by the argument parser.
    pub arkui_dsl_next_function: bool,

    /// Static ArkTS only enters a `build` render body after an ArkUI component annotation has
    /// established a component scope. Legacy ArkUI keeps its existing implicit struct behavior.
    pub ets_static_arkui_component_scope_depth: u32,

    /// Component bindings imported from the static ArkUI component module, plus locally declared
    /// static ArkUI components. This lets the static parser recognize current component APIs
    /// without reusing the legacy hard-coded component list.
    pub ets_static_arkui_component_names: IdentHashSet<'a>,

    /// Nesting depth of `parse_statement_list_item`. Static ETS uses this to
    /// distinguish a declaration directly in a source/namespace body from one
    /// nested in a block or control-flow statement.
    pub ets_statement_depth: u32,

    /// Statement depth at which the current source or namespace declaration
    /// list begins.
    pub ets_declaration_list_depth: Option<u32>,

    /// Whether the statement currently being parsed is a direct member of that
    /// declaration list.
    pub ets_in_declaration_scope: bool,

    /// The class/struct member currently being parsed is non-static and may
    /// therefore use `this` as its return type.
    pub ets_allow_this_return_type: bool,

    /// Active loop/switch nesting for static ETS break/continue validation.
    pub ets_loop_depth: u32,
    pub ets_switch_depth: u32,

    /// Type declarations seen so far. Static ETS does not allow a type object
    /// to be used as an ordinary runtime value.
    pub ets_type_names: IdentHashSet<'a>,
}

impl<'a> ParserState<'a> {
    pub fn new(allocator: &'a Allocator) -> Self {
        Self {
            not_parenthesized_arrow: FxHashSet::default(),
            cover_elements: ArenaVec::new_in(&allocator),
            mentions_await: false,
            cover_depth: 0,
            cover_parenthesized: ArenaVec::new_in(&allocator),
            type_argument_depth: 0,
            type_argument_lookahead: None,
            cover_initialized_name: FxHashMap::default(),
            trailing_commas: FxHashMap::default(),
            parenthesized_targets: ArenaVec::new_in(&allocator),
            statement_checkpoints: Vec::new(),
            encountered_await_identifier: false,
            arkui_dsl_depth: 0,
            arkui_dsl_next_function: false,
            ets_static_arkui_component_scope_depth: 0,
            ets_static_arkui_component_names: IdentHashSet::default(),
            ets_statement_depth: 0,
            ets_declaration_list_depth: None,
            ets_in_declaration_scope: false,
            ets_allow_this_return_type: false,
            ets_loop_depth: 0,
            ets_switch_depth: 0,
            ets_type_names: IdentHashSet::default(),
        }
    }
}
