//! ArkUI parsing functions
//!
//! This module contains parsing logic for HarmonyOS ArkUI syntax including:
//! - Struct declarations (`struct ComponentName { ... }`)
//! - Annotation declarations (`annotation MyAnnotation { ... }`)
//! - ArkUI component expressions (`Column() { ... }`)

use oxc_allocator::{ArenaBox, ArenaVec};
use oxc_ast::ast::*;
use oxc_span::{GetSpan, Span};
use oxc_str::Ident;

use crate::{
    ArkTsOptions, Context, EtsStaticArkUiOptions, ParserConfig as Config, ParserImpl,
    StatementContext, diagnostics,
    lexer::Kind,
    modifiers::{ModifierKind, ModifierKinds, Modifiers},
};

use super::FunctionKind;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ArkUIArgumentContext {
    None,
    SkipFirst,
    All,
}

#[derive(Clone, Copy)]
enum ArkUiDslOptions<'a> {
    Legacy(&'a ArkTsOptions),
    EtsStatic(&'a EtsStaticArkUiOptions),
}

impl ArkUiDslOptions<'_> {
    fn has_component(self, name: &str) -> bool {
        match self {
            Self::Legacy(options) => options.components.iter().any(|component| component == name),
            Self::EtsStatic(options) => {
                options.components.iter().any(|component| component == name)
            }
        }
    }

    fn has_render_method(self, name: &str) -> bool {
        match self {
            Self::Legacy(options) => options.render_methods.iter().any(|method| method == name),
            Self::EtsStatic(options) => options.render_methods.iter().any(|method| method == name),
        }
    }

    fn has_render_decorator(self, name: &str) -> bool {
        match self {
            Self::Legacy(options) => {
                options.render_decorators.iter().any(|decorator| decorator == name)
            }
            Self::EtsStatic(options) => {
                options.render_decorators.iter().any(|decorator| decorator == name)
            }
        }
    }

    fn has_styles_decorator(self, name: &str) -> bool {
        match self {
            Self::Legacy(options) => options.styles_decorator.as_deref() == Some(name),
            Self::EtsStatic(options) => options.styles_decorator.as_deref() == Some(name),
        }
    }

    fn has_extend_decorator(self, name: &str) -> bool {
        match self {
            Self::Legacy(options) => {
                options.extend_decorators.iter().any(|decorator| decorator == name)
            }
            Self::EtsStatic(options) => {
                options.extend_decorators.iter().any(|decorator| decorator == name)
            }
        }
    }

    fn has_parameter_ui_callback(self, name: &str) -> bool {
        match self {
            Self::Legacy(options) => {
                options.parameter_ui_callbacks.iter().any(|callback| callback == name)
            }
            Self::EtsStatic(options) => {
                options.parameter_ui_callbacks.iter().any(|callback| callback == name)
            }
        }
    }

    fn has_attribute_ui_callback(self, component: &str, attribute: &str) -> bool {
        match self {
            Self::Legacy(options) => options.attribute_ui_callbacks.iter().any(|callback| {
                callback.component == component
                    && callback.attributes.iter().any(|name| name == attribute)
            }),
            Self::EtsStatic(options) => options.attribute_ui_callbacks.iter().any(|callback| {
                callback.component == component
                    && callback.attributes.iter().any(|name| name == attribute)
            }),
        }
    }

    fn annotations(self) -> bool {
        match self {
            Self::Legacy(options) => options.annotations,
            Self::EtsStatic(options) => options.annotations,
        }
    }
}

impl<'a, C: Config> ParserImpl<'a, C> {
    /// Both ETS dialects have an ArkUI DSL, but they enter it through different grammar paths.
    ///
    /// Legacy ArkUI uses its historic implicit `struct build()` behavior. Static ArkTS only enters
    /// the same AST representation from an explicitly annotated ArkUI 1.2 component or Builder
    /// context. Keeping that distinction here prevents static ETS trailing blocks from being
    /// reinterpreted as legacy ArkUI syntax.
    pub(crate) fn supports_arkui_dsl(&self) -> bool {
        self.source_type.is_arkui() || self.source_type.is_ets_static()
    }

    fn arkui_dsl_options(&self) -> Option<ArkUiDslOptions<'_>> {
        if self.source_type.is_arkui() {
            self.arkui_options.legacy.as_ref().map(ArkUiDslOptions::Legacy)
        } else if self.source_type.is_ets_static() {
            self.arkui_options.ets_static.as_ref().map(ArkUiDslOptions::EtsStatic)
        } else {
            None
        }
    }

    pub(crate) fn arkts_annotations_enabled(&self) -> bool {
        self.source_type.is_ets_static()
            || (self.source_type.is_arkui()
                && self.arkui_dsl_options().is_none_or(ArkUiDslOptions::annotations))
    }

    pub(crate) fn at_arkts_annotation_declaration(&mut self) -> bool {
        self.arkts_annotations_enabled()
            && self.at(Kind::At)
            && self.lexer.peek_token().kind() == Kind::Interface
    }

    pub(crate) fn is_in_arkui_dsl_context(&self) -> bool {
        self.state.arkui_dsl_depth > 0
    }

    pub(crate) fn is_builtin_arkui_component(&self, expression: &Expression<'a>) -> bool {
        let Expression::Identifier(identifier) = expression else { return false };
        if self.source_type.is_ets_static()
            && !self.is_ets_static_arkui_callback(expression)
            && self.state.ets_static_arkui_component_names.contains(&identifier.name)
        {
            return true;
        }
        if let Some(options) = self.arkui_dsl_options() {
            return options.has_component(identifier.name.as_str());
        }
        if self.source_type.is_ets_static() {
            if self.is_ets_static_arkui_callback(expression) {
                return false;
            }
            // Static ArkUI components, including project-local components imported from another
            // source file, follow the PascalCase naming rule. This avoids maintaining a stale
            // duplicate of the rapidly changing SDK component list in the parser.
            return identifier.name.as_bytes().first().is_some_and(u8::is_ascii_uppercase);
        }
        matches!(
            identifier.name.as_str(),
            "AbilityComponent"
                | "AlphabetIndexer"
                | "Animator"
                | "Badge"
                | "Blank"
                | "Button"
                | "Calendar"
                | "CalendarPicker"
                | "Camera"
                | "Canvas"
                | "Checkbox"
                | "CheckboxGroup"
                | "Circle"
                | "ColorPicker"
                | "ColorPickerDialog"
                | "Column"
                | "ColumnSplit"
                | "Counter"
                | "DataPanel"
                | "DatePicker"
                | "Divider"
                | "Ellipse"
                | "Flex"
                | "FlowItem"
                | "FolderStack"
                | "FormComponent"
                | "FormLink"
                | "Gauge"
                | "GeometryView"
                | "Grid"
                | "GridCol"
                | "GridContainer"
                | "GridItem"
                | "GridRow"
                | "Hyperlink"
                | "Image"
                | "ImageAnimator"
                | "ImageSpan"
                | "Line"
                | "List"
                | "ListItem"
                | "ListItemGroup"
                | "LoadingProgress"
                | "Marquee"
                | "Menu"
                | "MenuItem"
                | "MenuItemGroup"
                | "NavDestination"
                | "NavRouter"
                | "Navigation"
                | "Navigator"
                | "NodeContainer"
                | "Option"
                | "PageTransitionEnter"
                | "PageTransitionExit"
                | "Panel"
                | "Path"
                | "PatternLock"
                | "PluginComponent"
                | "Polygon"
                | "Polyline"
                | "Progress"
                | "QRCode"
                | "Radio"
                | "Rating"
                | "Rect"
                | "RelativeContainer"
                | "Refresh"
                | "RemoteWindow"
                | "RichEditor"
                | "RichText"
                | "Row"
                | "RowSplit"
                | "Scroll"
                | "ScrollBar"
                | "Search"
                | "Section"
                | "Select"
                | "Shape"
                | "Sheet"
                | "SideBarContainer"
                | "Slider"
                | "Span"
                | "Stack"
                | "Stepper"
                | "StepperItem"
                | "Swiper"
                | "SymbolGlyph"
                | "SymbolSpan"
                | "Tabs"
                | "TabContent"
                | "Text"
                | "TextArea"
                | "TextClock"
                | "TextInput"
                | "TextPicker"
                | "TextTimer"
                | "TimePicker"
                | "Toggle"
                | "Video"
                | "WaterFlow"
                | "Web"
                | "XComponent"
        )
    }

    fn is_ets_static_arkui_callback(&self, expression: &Expression<'a>) -> bool {
        self.source_type.is_ets_static()
            && matches!(
                Self::arkui_call_root_identifier(expression),
                Some("ForEach" | "LazyForEach" | "Repeat")
            )
    }

    pub(crate) fn in_arkui_dsl_context<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        self.state.arkui_dsl_depth += 1;
        let result = f(self);
        self.state.arkui_dsl_depth -= 1;
        result
    }

    pub(crate) fn without_arkui_dsl_context<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let depth = self.state.arkui_dsl_depth;
        self.state.arkui_dsl_depth = 0;
        let result = f(self);
        self.state.arkui_dsl_depth = depth;
        result
    }

    pub(crate) fn take_next_arkui_dsl_function(&mut self) -> bool {
        std::mem::take(&mut self.state.arkui_dsl_next_function)
    }

    pub(crate) fn next_function_in_arkui_dsl<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let previous = self.state.arkui_dsl_next_function;
        self.state.arkui_dsl_next_function = true;
        let result = f(self);
        self.state.arkui_dsl_next_function = previous;
        result
    }

    fn in_ets_static_arkui_component_scope<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        debug_assert!(self.source_type.is_ets_static());
        self.state.ets_static_arkui_component_scope_depth += 1;
        let result = f(self);
        self.state.ets_static_arkui_component_scope_depth -= 1;
        result
    }

    fn is_in_ets_static_arkui_component_scope(&self) -> bool {
        self.state.ets_static_arkui_component_scope_depth > 0
    }

    pub(crate) fn is_arkui_render_method(&self, name: &str) -> bool {
        self.arkui_dsl_options().map_or_else(
            || matches!(name, "build" | "pageTransition"),
            |options| options.has_render_method(name),
        )
    }

    pub(crate) fn is_arkui_render_method_in_current_scope(&self, name: &str) -> bool {
        self.is_arkui_render_method(name)
            && (self.source_type.is_arkui() || self.is_in_ets_static_arkui_component_scope())
    }

    pub(crate) fn decorators_enable_arkui_dsl(&self, decorators: &[Decorator<'a>]) -> bool {
        decorators.iter().any(|decorator| self.is_arkui_dsl_decorator(&decorator.expression))
    }

    fn is_arkui_dsl_decorator(&self, expression: &Expression<'a>) -> bool {
        match expression {
            Expression::Identifier(ident) => self.arkui_dsl_options().map_or_else(
                || matches!(ident.name.as_str(), "Builder" | "LocalBuilder" | "Styles"),
                |options| {
                    options.has_render_decorator(ident.name.as_str())
                        || options.has_styles_decorator(ident.name.as_str())
                },
            ),
            Expression::CallExpression(call) => {
                let Expression::Identifier(ident) = &call.callee else { return false };
                self.arkui_dsl_options().map_or_else(
                    || matches!(ident.name.as_str(), "Extend" | "AnimatableExtend"),
                    |options| options.has_extend_decorator(ident.name.as_str()),
                )
            }
            _ => false,
        }
    }

    pub(crate) fn arkui_argument_context(
        &self,
        expression: &Expression<'a>,
    ) -> ArkUIArgumentContext {
        if let Expression::Identifier(identifier) = expression {
            let is_parameter_callback = self.arkui_dsl_options().map_or_else(
                || matches!(identifier.name.as_str(), "ForEach" | "LazyForEach"),
                |options| options.has_parameter_ui_callback(identifier.name.as_str()),
            );
            if is_parameter_callback {
                return ArkUIArgumentContext::SkipFirst;
            }
        }

        let Expression::StaticMemberExpression(member) = expression else {
            return ArkUIArgumentContext::None;
        };
        let attribute = member.property.name.as_str();
        let component = Self::arkui_call_root_identifier(&member.object);
        let Some(component) = component else { return ArkUIArgumentContext::None };
        let is_attribute_callback = self.arkui_dsl_options().map_or_else(
            || component == "Repeat" && matches!(attribute, "each" | "template"),
            |options| options.has_attribute_ui_callback(component, attribute),
        );
        if is_attribute_callback { ArkUIArgumentContext::All } else { ArkUIArgumentContext::None }
    }

    fn arkui_call_root_identifier<'b>(mut expression: &'b Expression<'a>) -> Option<&'b str> {
        loop {
            match expression {
                Expression::Identifier(identifier) => return Some(identifier.name.as_str()),
                Expression::CallExpression(call) => expression = &call.callee,
                Expression::StaticMemberExpression(member) => expression = &member.object,
                Expression::ArkUIComponentExpression(component) => expression = &component.callee,
                _ => return None,
            }
        }
    }

    fn is_ets_static_arkui_component_declaration(&self, decorators: &[Decorator<'a>]) -> bool {
        self.source_type.is_ets_static()
            && decorators.iter().any(|decorator| {
                let name = match &decorator.expression {
                    Expression::Identifier(identifier) => Some(identifier.name.as_str()),
                    Expression::CallExpression(call) => {
                        let Expression::Identifier(identifier) = &call.callee else {
                            return false;
                        };
                        Some(identifier.name.as_str())
                    }
                    _ => None,
                };
                matches!(name, Some("Component" | "ComponentV2" | "CustomDialog" | "Entry"))
            })
    }

    pub(crate) fn register_ets_static_arkui_component_imports(
        &mut self,
        import: &ImportDeclaration<'a>,
    ) {
        if !self.source_type.is_ets_static()
            || import.source.value.as_str() != Some("@ohos.arkui.component")
        {
            return;
        }
        let Some(specifiers) = &import.specifiers else { return };
        for specifier in specifiers {
            let local = match specifier {
                ImportDeclarationSpecifier::ImportSpecifier(specifier)
                    if specifier.import_kind == ImportOrExportKind::Value =>
                {
                    Some(specifier.local.name)
                }
                ImportDeclarationSpecifier::ImportDefaultSpecifier(specifier) => {
                    Some(specifier.local.name)
                }
                ImportDeclarationSpecifier::ImportSpecifier(_)
                | ImportDeclarationSpecifier::ImportNamespaceSpecifier(_) => None,
            };
            if let Some(local) = local {
                self.state.ets_static_arkui_component_names.insert(local);
            }
        }
    }

    fn register_ets_static_arkui_component(&mut self, name: Ident<'a>) {
        if self.source_type.is_ets_static() {
            self.state.ets_static_arkui_component_names.insert(name);
        }
    }

    /// Parse a struct statement
    ///
    /// ## Example
    /// ```arkui
    /// @Component
    /// struct MyComponent {
    ///   @State message: string = 'Hello';
    ///   build() {
    ///     Column() {}
    ///   }
    /// }
    /// ```
    pub(crate) fn parse_struct_statement(
        &mut self,
        start_span: u32,
        stmt_ctx: StatementContext,
        modifiers: &Modifiers,
        decorators: ArenaVec<'a, Decorator<'a>>,
    ) -> Statement<'a> {
        if self.source_type.is_ets_static() && !self.state.ets_in_declaration_scope {
            self.error(diagnostics::ets_nested_declaration("Struct", Span::empty(start_span)));
        }
        let decl = self.parse_struct_declaration(start_span, modifiers, decorators);
        if stmt_ctx.is_single_statement() {
            self.error(diagnostics::class_declaration(Span::new(
                decl.span.start,
                decl.body.span.start,
            )));
        }
        Statement::StructStatement(decl)
    }

    /// Parse a struct declaration
    pub(crate) fn parse_struct_declaration(
        &mut self,
        start_span: u32,
        modifiers: &Modifiers,
        decorators: ArenaVec<'a, Decorator<'a>>,
    ) -> ArenaBox<'a, StructStatement<'a>> {
        self.bump_any(); // advance `struct`

        // Move span start to decorator position if decorators exist
        let mut start_span = start_span;
        if let Some(d) = decorators.first() {
            start_span = d.span.start;
        }

        let id = if self.cur_kind().is_binding_identifier() {
            self.parse_binding_identifier()
        } else {
            self.unexpected::<BindingIdentifier<'a>>()
        };
        self.register_ets_type_name(id.name);

        let type_parameters = if self.is_ts { self.parse_ts_type_parameters() } else { None };
        let (extends, implements) = self.parse_heritage_clause(Self::parse_class_extends_clause);
        let mut super_class = None;
        let mut super_type_arguments = None;
        if let Some(extends) = extends {
            let mut extends = extends.into_vec();
            if !extends.is_empty() {
                let (expression, type_arguments) = extends.remove(0);
                super_class = Some(expression);
                super_type_arguments = type_arguments;
                for (expression, type_arguments) in extends {
                    let expression_span = expression.span();
                    let span = type_arguments.map_or(expression_span, |type_arguments| {
                        expression_span.merge(type_arguments.span)
                    });
                    self.error(diagnostics::classes_can_only_extend_single_class(span));
                }
            }
        }
        let is_ets_static_arkui_component =
            self.is_ets_static_arkui_component_declaration(decorators.as_slice());
        if is_ets_static_arkui_component {
            self.register_ets_static_arkui_component(id.name);
        }
        let body = if is_ets_static_arkui_component {
            self.in_ets_static_arkui_component_scope(Self::parse_struct_body)
        } else {
            self.parse_struct_body()
        };

        self.verify_modifiers(
            modifiers,
            ModifierKinds::new([ModifierKind::Declare, ModifierKind::Abstract]),
            true,
            diagnostics::modifier_cannot_be_used_here,
        );

        let span = self.end_span(start_span);

        let r#abstract = modifiers.contains(ModifierKind::Abstract);
        let declare = modifiers.contains(ModifierKind::Declare);

        let mut strukt = StructStatement::boxed(
            span,
            decorators,
            id,
            type_parameters,
            super_class,
            super_type_arguments,
            implements.map_or_else(|| ArenaVec::new_in(self), |(_, implements)| implements),
            body,
            r#abstract,
            declare,
            self,
        );
        if self.source_type.is_ets_static() {
            strukt.r#final = modifiers.contains(ModifierKind::Final);
            strukt.native = modifiers.contains(ModifierKind::Native);
            strukt.r#static = modifiers.contains(ModifierKind::Static);
        }
        strukt
    }

    /// Parse an annotation statement
    ///
    /// ## Example
    /// ```arkts
    /// @interface MyAnnotation {
    ///   value: string;
    ///   count?: number;
    /// }
    /// ```
    pub(crate) fn parse_annotation_statement(
        &mut self,
        start_span: u32,
        stmt_ctx: StatementContext,
        modifiers: &Modifiers,
        decorators: ArenaVec<'a, Decorator<'a>>,
    ) -> Statement<'a> {
        let decl = self.parse_annotation_declaration(start_span, modifiers, decorators);
        if stmt_ctx.is_single_statement() {
            self.error(diagnostics::class_declaration(Span::new(
                decl.span.start,
                decl.body.span.start,
            )));
        }
        Statement::AnnotationDeclaration(decl)
    }

    /// Parse an annotation declaration
    ///
    /// Parses `@interface MyAnnotation { ... }` syntax
    pub(crate) fn parse_annotation_declaration(
        &mut self,
        start_span: u32,
        modifiers: &Modifiers,
        decorators: ArenaVec<'a, Decorator<'a>>,
    ) -> ArenaBox<'a, AnnotationDeclaration<'a>> {
        let at_span = self.cur_token().span();
        self.expect(Kind::At);
        let interface_span = self.cur_token().span();
        self.expect(Kind::Interface);
        if at_span.end != interface_span.start {
            self.error(diagnostics::whitespace_in_annotation_declaration(Span::new(
                at_span.end,
                interface_span.start,
            )));
        }

        if !self.ctx.has_top_level() {
            self.error(diagnostics::annotation_declaration_not_top_level(Span::new(
                start_span,
                interface_span.end,
            )));
        }

        let id = if self.at(Kind::Await) {
            let name = self.parse_identifier_name();
            BindingIdentifier::new(name.span, name.name, self)
        } else if self.cur_kind().is_binding_identifier() {
            self.parse_binding_identifier()
        } else {
            self.unexpected::<BindingIdentifier<'a>>()
        };

        self.register_ets_type_name(id.name);
        if self.source_type.is_ets_static() {
            self.module_record_builder.register_ets_annotation(id.name.into());
            for modifier in modifiers.iter() {
                if matches!(
                    modifier.kind,
                    ModifierKind::Public | ModifierKind::Private | ModifierKind::Protected
                ) {
                    self.error(diagnostics::ets_annotation_access_modifier(modifier.span()));
                }
            }
        }

        let body = self.parse_annotation_body();

        self.verify_modifiers(
            modifiers,
            ModifierKinds::new([ModifierKind::Declare]),
            true,
            diagnostics::modifier_cannot_be_used_here,
        );

        let span = self.end_span(start_span);

        let declare = modifiers.contains(ModifierKind::Declare);

        AnnotationDeclaration::boxed(span, decorators, id, body, declare, self)
    }

    /// Parse annotation body containing properties
    fn parse_annotation_body(&mut self) -> ArenaBox<'a, AnnotationBody<'a>> {
        let span = self.cur_start();
        let annotation_elements =
            self.parse_normal_list_breakable(Kind::LCurly, Kind::RCurly, |p| {
                if p.at(Kind::Semicolon) {
                    let span = p.cur_token().span();
                    p.bump_any();
                    p.error(diagnostics::invalid_annotation_member(span));
                }
                Some(Self::parse_annotation_element(p))
            });
        AnnotationBody::boxed(self.end_span(span), annotation_elements, self)
    }

    /// Parse an annotation element (property)
    fn parse_annotation_element(&mut self) -> AnnotationElement<'a> {
        let span = self.cur_start();

        let decorators = self.parse_decorators();
        let modifiers = self.parse_modifiers(
            /* permit_const_as_modifier */ true,
            /* stop_on_start_of_class_static_block */ true,
        );

        if !decorators.is_empty()
            || modifiers.kinds() != ModifierKinds::none()
            || self.cur_kind() != Kind::Ident
        {
            self.error(diagnostics::invalid_annotation_member(Span::new(
                span,
                self.cur_token().span().end,
            )));
        }

        self.verify_modifiers(
            &modifiers,
            ModifierKinds::none(),
            false,
            diagnostics::cannot_appear_on_class_elements,
        );

        // Parse property key
        let name = self.parse_property_name();

        // Parse optional type annotation
        let type_annotation = if self.is_ts && self.eat(Kind::Colon) {
            let span = self.cur_start();
            let ts_type = self.parse_ts_type();
            Some(TSTypeAnnotation::boxed(self.end_span(span), ts_type, self))
        } else {
            None
        };

        // Parse optional initializer (default value)
        let initializer = self
            .eat(Kind::Eq)
            .then(|| self.context(Context::In, Context::Yield | Context::Await, Self::parse_expr));
        if self.source_type.is_ets_static()
            && let Some(initializer) = &initializer
        {
            self.check_ets_annotation_value(initializer);
        }

        // Semicolon is optional in annotation bodies
        let _ = self.eat(Kind::Semicolon);

        let r#type = PropertyDefinitionType::PropertyDefinition;
        let property_def = PropertyDefinition::boxed(
            self.end_span(span),
            r#type,
            decorators,
            name,
            type_annotation,
            initializer,
            modifiers.contains(ModifierKind::Static),
            false, // declare
            modifiers.contains(ModifierKind::Override),
            false, // optional - not supported
            false, // definite - not supported
            modifiers.contains(ModifierKind::Readonly),
            modifiers.accessibility(),
            self,
        );

        AnnotationElement::PropertyDefinition(property_def)
    }

    /// Parse struct body containing properties and methods
    fn parse_struct_body(&mut self) -> ArenaBox<'a, StructBody<'a>> {
        let span = self.cur_start();
        let struct_elements = self.parse_normal_list_breakable(Kind::LCurly, Kind::RCurly, |p| {
            // Skip empty struct element `;`
            if p.eat(Kind::Semicolon) {
                while p.eat(Kind::Semicolon) {
                    // consume multiple semicolons
                }
                if p.at(Kind::RCurly) {
                    return None;
                }
            }
            Some(Self::parse_struct_element(p))
        });
        StructBody::boxed(self.end_span(span), struct_elements, self)
    }

    /// Parse a struct element (property or method)
    fn parse_struct_element(&mut self) -> StructElement<'a> {
        let span = self.cur_start();

        let decorators = self.parse_decorators();
        let modifiers = self.parse_modifiers(
            /* permit_const_as_modifier */ true,
            /* stop_on_start_of_class_static_block */ true,
        );

        if self.source_type.is_ets_static() && self.at(Kind::Overload) {
            return StructElement::ETSOverloadDeclaration(self.parse_ets_overload_declaration(
                span,
                decorators,
                &modifiers,
                ETSOverloadDeclarationKind::StructMethod,
            ));
        }

        if self.at(Kind::Static) && self.lexer.peek_token().kind() == Kind::LCurly {
            for decorator in decorators {
                self.error(diagnostics::decorators_are_not_valid_here(decorator.span));
            }
            self.verify_modifiers(
                &modifiers,
                ModifierKinds::none(),
                false,
                diagnostics::modifiers_cannot_appear_here,
            );
            self.bump_any();
            let ClassElement::StaticBlock(block) = self.parse_class_static_block(span) else {
                unreachable!();
            };
            return StructElement::StaticBlock(block);
        }

        self.verify_modifiers(
            &modifiers,
            ModifierKinds::all_except([ModifierKind::Export]),
            false,
            diagnostics::cannot_appear_on_class_elements,
        );

        // Check for get/set accessors (similar to class elements)
        let r#abstract = modifiers.contains(ModifierKind::Abstract);
        let r#type = if r#abstract {
            MethodDefinitionType::TSAbstractMethodDefinition
        } else {
            MethodDefinitionType::MethodDefinition
        };
        if self.parse_contextual_modifier(Kind::Get) {
            return StructElement::MethodDefinition(self.parse_struct_accessor_declaration(
                span,
                r#type,
                MethodDefinitionKind::Get,
                &modifiers,
                decorators,
            ));
        }

        if self.parse_contextual_modifier(Kind::Set) {
            return StructElement::MethodDefinition(self.parse_struct_accessor_declaration(
                span,
                r#type,
                MethodDefinitionKind::Set,
                &modifiers,
                decorators,
            ));
        }

        if matches!(self.cur_kind(), Kind::Constructor | Kind::Str)
            && !modifiers.contains(ModifierKind::Static)
            && let Some(name) = self.parse_constructor_name()
        {
            let ClassElement::MethodDefinition(method) =
                self.parse_constructor_declaration(span, r#type, name, &modifiers, decorators)
            else {
                unreachable!();
            };
            return StructElement::MethodDefinition(method);
        }

        if self.is_index_signature() {
            for decorator in decorators {
                self.error(diagnostics::decorators_are_not_valid_here(decorator.span));
            }
            self.verify_modifiers(
                &modifiers,
                ModifierKinds::new([ModifierKind::Readonly, ModifierKind::Static]),
                true,
                diagnostics::cannot_appear_on_an_index_signature,
            );
            return StructElement::TSIndexSignature(
                self.parse_index_signature_declaration(span, &modifiers),
            );
        }

        // Parse property or method declaration (similar to class)
        if self.cur_kind().is_identifier_or_keyword()
            || self.at(Kind::Star)
            || self.at(Kind::LBrack)
        {
            return self.parse_property_or_method_declaration_for_struct(
                span, r#type, &modifiers, decorators,
            );
        }

        // Otherwise parse as property definition
        self.parse_property_definition_for_struct(span, &modifiers, decorators)
    }

    /// Parse property or method declaration for struct (similar to class)
    fn parse_property_or_method_declaration_for_struct(
        &mut self,
        span: u32,
        r#type: MethodDefinitionType,
        modifiers: &Modifiers,
        decorators: ArenaVec<'a, Decorator<'a>>,
    ) -> StructElement<'a> {
        let generator = self.eat(Kind::Star).then_some(self.prev_token_end - 1);
        let name = self.parse_property_name();
        let computed = name.is_computed();

        // Handle optional ? token (aligned with class parsing)
        let cur_token = self.cur_token();
        let optional_span = (cur_token.kind() == Kind::Question).then(|| {
            let span = cur_token.span();
            self.bump_any();
            span
        });
        let optional = optional_span.is_some();

        // Check if this is a method (generator or has parentheses or type parameters)
        if generator.is_some() || matches!(self.cur_kind(), Kind::LParen | Kind::LAngle) {
            return StructElement::MethodDefinition(self.parse_method_declaration_for_struct(
                span, r#type, generator, name, computed, optional, modifiers, decorators,
            ));
        }

        // Otherwise parse as property
        let definite_token_start = self.at(Kind::Bang).then(|| self.cur_start());
        let definite = self.eat(Kind::Bang);

        if definite && let Some(optional_span) = optional_span {
            self.error(diagnostics::optional_definite_property(
                optional_span,
                Span::sized(self.prev_token_end - 1, 1),
            ));
        }

        if modifiers.contains(ModifierKind::Accessor) {
            let ClassElement::AccessorProperty(property) = self.parse_class_accessor_property(
                span,
                name,
                definite_token_start,
                modifiers,
                decorators,
            ) else {
                unreachable!();
            };
            return StructElement::AccessorProperty(property);
        }

        self.parse_property_declaration_for_struct(
            span,
            name,
            optional_span,
            definite,
            modifiers,
            decorators,
        )
    }

    /// Parse method declaration for struct (similar to class)
    fn parse_method_declaration_for_struct(
        &mut self,
        span: u32,
        r#type: MethodDefinitionType,
        generator: Option<u32>,
        name: PropertyKey<'a>,
        computed: bool,
        optional: bool,
        modifiers: &Modifiers,
        decorators: ArenaVec<'a, Decorator<'a>>,
    ) -> ArenaBox<'a, MethodDefinition<'a>> {
        let is_arkui_dsl_method = self.supports_arkui_dsl()
            && ((!computed
                && name.static_name().is_some_and(|name| {
                    name.as_str()
                        .is_some_and(|name| self.is_arkui_render_method_in_current_scope(name))
                }))
                || self.decorators_enable_arkui_dsl(decorators.as_slice()));
        let mut value =
            self.with_ets_this_return_type(!modifiers.contains(ModifierKind::Static), |p| {
                if is_arkui_dsl_method {
                    p.next_function_in_arkui_dsl(|p| {
                        p.parse_method(
                            modifiers.contains(ModifierKind::Async),
                            generator,
                            FunctionKind::ClassMethod,
                        )
                    })
                } else {
                    p.parse_method(
                        modifiers.contains(ModifierKind::Async),
                        generator,
                        FunctionKind::ClassMethod,
                    )
                }
            });
        if self.source_type.is_ets_static() {
            value.r#final = modifiers.contains(ModifierKind::Final);
            value.native = modifiers.contains(ModifierKind::Native);
        }
        let mut method = MethodDefinition::boxed(
            self.end_span(span),
            r#type,
            decorators,
            name,
            value,
            MethodDefinitionKind::Method,
            modifiers.contains(ModifierKind::Static),
            modifiers.contains(ModifierKind::Override),
            optional,
            modifiers.accessibility(),
            self,
        );
        if self.source_type.is_ets_static() {
            method.r#final = modifiers.contains(ModifierKind::Final);
            method.native = modifiers.contains(ModifierKind::Native);
        }
        method
    }

    /// Parse property declaration for struct (similar to class)
    fn parse_property_declaration_for_struct(
        &mut self,
        span: u32,
        name: PropertyKey<'a>,

        optional_span: Option<Span>,
        definite: bool,
        modifiers: &Modifiers,
        decorators: ArenaVec<'a, Decorator<'a>>,
    ) -> StructElement<'a> {
        let optional = optional_span.is_some();

        // Parse optional type annotation
        let type_annotation = if self.is_ts && self.eat(Kind::Colon) {
            let span = self.cur_start();
            let ts_type = self.parse_ts_type();
            Some(TSTypeAnnotation::boxed(self.end_span(span), ts_type, self))
        } else {
            None
        };

        // Parse optional initializer
        let initializer = self
            .eat(Kind::Eq)
            .then(|| self.context(Context::In, Context::Yield | Context::Await, Self::parse_expr));

        // Semicolon is optional in struct bodies
        let _ = self.eat(Kind::Semicolon);

        let r#type = PropertyDefinitionType::PropertyDefinition;
        let property_def = PropertyDefinition::boxed(
            self.end_span(span),
            r#type,
            decorators,
            name,
            type_annotation,
            initializer,
            modifiers.contains(ModifierKind::Static),
            false, // declare
            modifiers.contains(ModifierKind::Override),
            optional,
            definite,
            modifiers.contains(ModifierKind::Readonly),
            modifiers.accessibility(),
            self,
        );

        StructElement::PropertyDefinition(property_def)
    }

    /// Parse an accessor declaration (get/set) for struct
    fn parse_struct_accessor_declaration(
        &mut self,
        span: u32,
        r#type: MethodDefinitionType,
        kind: MethodDefinitionKind,
        modifiers: &Modifiers,
        decorators: ArenaVec<'a, Decorator<'a>>,
    ) -> ArenaBox<'a, MethodDefinition<'a>> {
        let name = self.parse_property_name();
        let mut value =
            self.with_ets_this_return_type(!modifiers.contains(ModifierKind::Static), |p| {
                p.parse_method(
                    modifiers.contains(ModifierKind::Async),
                    None,
                    FunctionKind::ClassMethod,
                )
            });
        if self.source_type.is_ets_static() {
            value.r#final = modifiers.contains(ModifierKind::Final);
            value.native = modifiers.contains(ModifierKind::Native);
        }
        let mut method_definition = MethodDefinition::boxed(
            self.end_span(span),
            r#type,
            decorators,
            name,
            value,
            kind,
            modifiers.contains(ModifierKind::Static),
            modifiers.contains(ModifierKind::Override),
            false,
            modifiers.accessibility(),
            self,
        );
        if self.source_type.is_ets_static() {
            method_definition.r#final = modifiers.contains(ModifierKind::Final);
            method_definition.native = modifiers.contains(ModifierKind::Native);
        }
        match kind {
            MethodDefinitionKind::Get => self.check_getter(&method_definition.value),
            MethodDefinitionKind::Set => self.check_setter(&method_definition.value),
            _ => {}
        }
        self.verify_modifiers(
            modifiers,
            ModifierKinds::all_except([ModifierKind::Async, ModifierKind::Declare]),
            false,
            diagnostics::modifier_cannot_be_used_here,
        );
        method_definition
    }

    /// Parse a property definition for struct (fallback when not identifier/keyword/star/bracket)
    fn parse_property_definition_for_struct(
        &mut self,
        span: u32,
        modifiers: &Modifiers,
        decorators: ArenaVec<'a, Decorator<'a>>,
    ) -> StructElement<'a> {
        // Parse property key
        let name = self.parse_property_name();
        let optional_span = (self.cur_token().kind() == Kind::Question).then(|| {
            let span = self.cur_token().span();
            self.bump_any();
            span
        });
        let definite = self.eat(Kind::Bang);

        if definite && let Some(optional_span) = optional_span {
            self.error(diagnostics::optional_definite_property(
                optional_span,
                Span::sized(self.prev_token_end - 1, 1),
            ));
        }

        self.parse_property_declaration_for_struct(
            span,
            name,
            optional_span,
            definite,
            modifiers,
            decorators,
        )
    }

    /// Parse an ArkUI component expression after arguments have been parsed
    pub(crate) fn parse_arkui_component_expression_after_args(
        &mut self,
        span: u32,
        callee: Expression<'a>,
        type_arguments: Option<ArenaBox<'a, TSTypeParameterInstantiation<'a>>>,
        arguments: ArenaVec<'a, Argument<'a>>,
    ) -> Expression<'a> {
        // Parse children block
        let (children, has_children) = self.parse_arkui_component_children();

        // Parse the chain first so the span covers the chain expressions the node owns.
        let chain_expressions = self.parse_arkui_component_chain_expressions();
        let component_span = self.end_span(span);
        Expression::ArkUIComponentExpression(ArkUIComponentExpression::boxed(
            component_span,
            callee,
            type_arguments,
            arguments,
            children,
            has_children,
            chain_expressions,
            self,
        ))
    }

    fn parse_arkui_component_chain_expressions(&mut self) -> ArenaVec<'a, CallExpression<'a>> {
        let mut chain_expressions = ArenaVec::new_in(self);
        while self.at(Kind::Dot) {
            let checkpoint = self.checkpoint();
            self.bump_any();
            if !self.cur_kind().is_identifier_or_keyword() {
                self.rewind(checkpoint);
                break;
            }
            let ident_span = self.cur_start();
            let ident = self.parse_identifier_name();
            let type_arguments = if self.is_ts { self.try_parse_type_arguments() } else { None };
            if !self.at(Kind::LParen) {
                self.rewind(checkpoint);
                break;
            }
            let member_span = self.end_span(ident_span);
            let member_expr = Expression::new_static_member_expression(
                member_span,
                Expression::new_this_expression(member_span, self),
                ident,
                false,
                self,
            );
            let call_span = self.cur_start();
            let opening_span = self.cur_token().span();
            self.expect(Kind::LParen);
            let (exprs, _) = self.parse_delimited_list(
                Kind::RParen,
                Kind::Comma,
                opening_span,
                Self::parse_assignment_expression_or_higher,
            );
            let mut call_args = ArenaVec::new_in(self);
            for expr in exprs {
                call_args.push(Argument::from(expr));
            }
            self.expect(Kind::RParen);
            chain_expressions.push(CallExpression::new(
                self.end_span(call_span),
                member_expr,
                type_arguments,
                call_args,
                false,
                self,
            ));
        }
        chain_expressions
    }

    fn parse_arkui_component_children(&mut self) -> (ArenaVec<'a, ArkUIChild<'a>>, bool) {
        if !self.eat(Kind::LCurly) {
            return (ArenaVec::new_in(self), false);
        }
        let children = self.in_arkui_dsl_context(|p| {
            let mut children = ArenaVec::new_in(p);
            while !p.at(Kind::RCurly) && !p.has_fatal_error() {
                children.push(p.parse_arkui_child());
            }
            p.expect(Kind::RCurly);
            children
        });
        (children, true)
    }

    /// Parse an ArkUI child element
    fn parse_arkui_child(&mut self) -> ArkUIChild<'a> {
        let statement = self.parse_statement_list_item(StatementContext::StatementList);
        match statement {
            Statement::ExpressionStatement(statement) => match statement.unbox().expression {
                Expression::ArkUIComponentExpression(component) => ArkUIChild::Component(component),
                expression => ArkUIChild::Expression(self.alloc(expression)),
            },
            statement => ArkUIChild::Statement(self.alloc(statement)),
        }
    }
}
