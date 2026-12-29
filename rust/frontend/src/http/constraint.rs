//! Which output constraints a request may ask for.
//!
//! The worker compiles a schema into a grammar with XGrammar, which ignores or
//! weakens what it does not implement. Such schemas are refused here, before
//! the request reaches a worker.

use std::collections::BTreeSet;

use jsonschema::{Draft, Registry};
use serde_json::{Map, Value, json};

const MAX_BYTES: usize = 64 << 10;
const MAX_DEPTH: usize = 32;
const KEYWORDS: [&str; 19] = [
    "type", "properties", "required", "additionalProperties", "items", "anyOf", "enum", "const", "$ref", "$defs",
    "definitions", "title", "description", "default", "$schema", "minLength", "maxLength", "minItems", "maxItems",
];
const ANNOTATIONS: [&str; 6] = ["title", "description", "default", "$schema", "$defs", "definitions"];
/// Where the checked schema lives for references into it.
const ROOT: &str = "urn:gllm:schema";

/// Check that the grammar of `schema` would enforce all of it; `strict` adds
/// the shape that strict outputs require.
pub fn check_schema(schema: &Value, strict: bool) -> Result<(), String> {
    let Some(root) = schema.as_object() else { return Err("json_schema requires an object-valued schema.".into()) };
    if schema.to_string().len() > MAX_BYTES {
        return Err("JSON schema exceeds the 64 KiB limit.".into());
    }
    jsonschema::draft202012::meta::validate(schema).map_err(|e| format!("Invalid JSON schema: {e}"))?;
    let mut literals = Vec::new();
    visit(schema, strict, 0, &mut String::new(), &mut literals)?;
    // Only now are all references known to be local.
    check_literals(root, &literals)?;
    if strict && (schema["type"] != "object" || root.contains_key("anyOf")) {
        return Err("strict output requires an object root without anyOf.".into());
    }
    Ok(())
}

/// Check the subschema `node` at the JSON pointer `path`, collecting the
/// nodes with `enum` or `const` and their pointers.
fn visit<'a>(
    node: &'a Value, strict: bool, depth: usize, path: &mut String, literals: &mut Vec<(String, &'a Map<String, Value>)>,
) -> Result<(), String> {
    if depth > MAX_DEPTH {
        return Err("JSON schema nesting exceeds 32 levels.".into());
    }
    let Some(map) = node.as_object() else { return Err("Boolean subschemas are not supported yet.".into()) };
    let unknown: BTreeSet<_> = map.keys().filter(|k| !KEYWORDS.contains(&k.as_str())).collect();
    if !unknown.is_empty() {
        return Err(format!("Unsupported JSON schema keywords: {unknown:?}"));
    }
    if node["$ref"].as_str().is_some_and(|r| !r.starts_with('#')) {
        return Err("Only local JSON schema references are supported.".into());
    }
    // XGrammar gives these keywords precedence over sibling assertions;
    // JSON Schema instead requires their intersection. Do not silently
    // compile a weaker grammar, even when strict=false.
    for keyword in ["$ref", "anyOf"] {
        if map.contains_key(keyword) && map.keys().any(|k| k != keyword && !ANNOTATIONS.contains(&k.as_str())) {
            return Err(format!("{keyword} with sibling constraints is not supported."));
        }
    }
    let properties: BTreeSet<&str> = node["properties"].as_object().into_iter().flatten().map(|(k, _)| k.as_str()).collect();
    let required: BTreeSet<&str> = node["required"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    if !required.is_subset(&properties) {
        return Err("Required properties must have an explicit properties schema.".into());
    }
    if map.contains_key("const") || map.contains_key("enum") {
        literals.push((path.clone(), map));
    }
    let typed = |name: &str| match &node["type"] {
        Value::Array(types) => types.iter().any(|t| t == name),
        one => one == name,
    };
    for (kind, of, low, high) in [("String", "string", "minLength", "maxLength"), ("Array", "array", "minItems", "maxItems")] {
        if !map.contains_key(low) && !map.contains_key(high) {
            continue;
        }
        if !typed(of) {
            return Err(format!("{kind} length constraints require an explicit {of} type (optionally nullable)."));
        }
        if node[low].as_f64().unwrap_or(0.0) > node[high].as_f64().unwrap_or(f64::INFINITY) {
            return Err(format!("{low} must not exceed {high}."));
        }
    }
    if strict && (typed("object") || map.contains_key("properties")) {
        if node["additionalProperties"] != false {
            return Err("strict objects require additionalProperties=false.".into());
        }
        if required != properties {
            return Err("strict objects must list every property in required.".into());
        }
    }
    let mut child = |node: &'a Value, steps: &[&str]| {
        let len = path.len();
        for step in steps {
            path.push('/');
            path.push_str(&step.replace('~', "~0").replace('/', "~1"));
        }
        let checked = visit(node, strict, depth + 1, path, literals);
        path.truncate(len);
        checked
    };
    for key in ["properties", "$defs", "definitions"] {
        for (name, node) in node[key].as_object().into_iter().flatten() {
            child(node, &[key, name])?;
        }
    }
    if node["items"].is_boolean() {
        return Err("Boolean items schemas are not supported yet.".into());
    }
    for key in ["items", "additionalProperties"] {
        if node[key].is_object() {
            child(&node[key], &[key])?;
        }
    }
    for (i, node) in node["anyOf"].as_array().into_iter().flatten().enumerate() {
        child(node, &["anyOf", &i.to_string()])?;
    }
    Ok(())
}

/// `enum` and `const` also take precedence in the grammar. Keep the common
/// type+enum schemas, but refuse literals that would bypass another assertion.
fn check_literals(root: &Map<String, Value>, literals: &[(String, &Map<String, Value>)]) -> Result<(), String> {
    if literals.is_empty() {
        return Ok(());
    }
    let unusable = |_| "Cannot validate enum/const constraints.".to_owned();
    // One dialect, whatever the schema names.
    let mut root = root.clone();
    root.remove("$schema");
    let registry = Registry::new().draft(Draft::Draft202012).add(ROOT, Value::Object(root))
        .and_then(|r| r.prepare()).map_err(unusable)?;
    for (path, node) in literals {
        // The pointer is part of a URI.
        let path: String = path.bytes().map(|b| match b {
            b'/' | b'~' | b'-' | b'_' | b'.' => (b as char).to_string(),
            b if b.is_ascii_alphanumeric() => (b as char).to_string(),
            b => format!("%{b:02X}"),
        }).collect();
        let node_schema = json!({"$ref": format!("{ROOT}#{path}")});
        let validator = jsonschema::options().with_draft(Draft::Draft202012).with_registry(&registry)
            .build(&node_schema).map_err(|_| "Cannot validate enum/const constraints.".to_owned())?;
        let values = match node.get("const") {
            Some(value) => std::slice::from_ref(value),
            None => node["enum"].as_array().map_or(&[][..], Vec::as_slice),
        };
        if !values.iter().all(|v| validator.is_valid(v)) {
            return Err("enum/const values must satisfy all sibling constraints.".into());
        }
    }
    Ok(())
}

/// `tag` as an XGrammar structural tag: the current `{"format": ...}` form, or
/// the older `{"structures": [{"begin", "schema", "end"}], "triggers": [...]}`
/// form, which becomes a `triggered_tags` format.
pub fn structural_tag(tag: &Value) -> Result<Value, String> {
    let mut tag = tag.as_object().cloned().ok_or("structural_tag must be a JSON object.")?;
    if let Some(structures) = tag.get("structures") {
        let (Some(structures), Some(Value::Array(triggers))) = (structures.as_array(), tag.get("triggers")) else {
            return Err("structural_tag structures and triggers must be lists.".into());
        };
        let tags = structures.iter().map(|item| {
            if !item["schema"].is_object() {
                return Err("Each structural_tag structure needs an object schema.".to_owned());
            }
            let text = |key: &str| item.get(key).cloned().unwrap_or_else(|| json!(""));
            Ok(json!({"type": "tag", "begin": text("begin"), "end": text("end"),
                      "content": {"type": "json_schema", "json_schema": item["schema"]}}))
        }).collect::<Result<Vec<_>, _>>()?;
        let format = json!({"type": "triggered_tags", "triggers": triggers, "tags": tags});
        tag = Map::from_iter([("format".to_owned(), format)]);
    }
    if !tag.get("format").is_some_and(Value::is_object) {
        return Err("structural_tag requires a format object.".into());
    }
    tag.insert("type".into(), json!("structural_tag"));
    Ok(Value::Object(tag))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object(properties: Value) -> Value {
        let required: Vec<_> = properties.as_object().unwrap().keys().collect();
        json!({"type": "object", "properties": properties, "required": required, "additionalProperties": false})
    }

    #[track_caller]
    fn refused(schema: Value, strict: bool, why: &str) {
        let error = check_schema(&schema, strict).expect_err(&schema.to_string());
        assert!(error.contains(why), "{error}");
    }

    #[test]
    fn supported_schemas_pass() {
        for value in [
            json!({"type": "integer"}),
            json!({"type": "string", "minLength": 1, "maxLength": 36}),
            json!({"type": ["string", "null"], "maxLength": 2}),
            json!({"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}),
            json!({"type": "integer", "const": 1, "enum": [1, 2]}),
            json!({"type": "string", "enum": ["a", "中文"], "maxLength": 2}),
            json!({"anyOf": [{"type": "integer"}, {"type": "null"}], "description": "maybe"}),
        ] {
            check_schema(&object(json!({"x": value})), true).unwrap();
        }
        let mut schema = object(json!({"a/b ~%é": {"$ref": "#/$defs/X", "description": "one"}}));
        schema["$defs"] = json!({"X": {"type": "integer", "enum": [1, 2]}});
        schema["$schema"] = json!("http://json-schema.org/draft-07/schema#");
        check_schema(&schema, true).unwrap();
        check_schema(&json!({"type": "object"}), false).unwrap();
        check_schema(&json!({}), false).unwrap();
    }

    #[test]
    fn unenforceable_schemas_are_refused() {
        refused(json!([]), false, "object-valued");
        refused(json!({"type": "bad"}), false, "Invalid JSON schema");
        refused(json!({"type": "string", "pattern": "a"}), false, "Unsupported JSON schema keywords: {\"pattern\"}");
        refused(json!({"$ref": "https://example.com/schema"}), false, "Only local");
        refused(json!({"type": "string", "minItems": 1}), false, "explicit array type");
        refused(json!({"type": "array", "minItems": 3, "maxItems": 2}), false, "minItems must not exceed");
        refused(json!({"minLength": 1}), false, "explicit string type");
        refused(json!({"type": "string", "minLength": 4, "maxLength": 3}), false, "minLength must not exceed");
        for bounds in [json!({"minLength": -1}), json!({"maxLength": 1.5}), json!({"minLength": true})] {
            let mut schema = bounds;
            schema["type"] = json!("string");
            refused(schema, false, "Invalid JSON schema");
        }
        refused(json!({"type": "object", "required": ["x"]}), false, "Required properties");
        refused(json!({"type": "array", "items": true}), false, "Boolean items");
        refused(object(json!({"x": true})), false, "Boolean subschemas");
        refused(object(json!({"x": {"type": "integer", "anyOf": [{"const": 1}]}})), false, "anyOf with sibling");
        let mut schema = object(json!({"x": {"$ref": "#/$defs/X", "enum": [1]}}));
        schema["$defs"] = json!({"X": {"type": "integer"}});
        refused(schema, false, "$ref with sibling");
        let deep = (0..40).fold(json!({"type": "integer"}), |items, _| json!({"type": "array", "items": items}));
        refused(deep, false, "nesting");
        refused(json!({"description": "x".repeat(MAX_BYTES)}), false, "64 KiB");
    }

    #[test]
    fn literals_must_satisfy_their_siblings() {
        refused(object(json!({"x": {"type": "string", "maxLength": 1, "enum": ["too long"]}})), false, "enum/const");
        refused(object(json!({"a/b ~%é": {"type": "string", "enum": [1, "x"]}})), false, "enum/const values");
        // Through a reference.
        let referring = |value: Value| {
            let mut schema = object(json!({"x": {"type": "object", "properties": {"y": {"$ref": "#/$defs/Y"}}, "const": {"y": value}}}));
            schema["$defs"] = json!({"Y": {"type": "integer"}});
            schema
        };
        check_schema(&referring(json!(1)), false).unwrap();
        refused(referring(json!("one")), false, "enum/const values");
    }

    #[test]
    fn strict_requires_closed_objects() {
        let open = json!({"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]});
        check_schema(&open, false).unwrap();
        refused(open, true, "additionalProperties=false");
        let optional = json!({"type": "object", "properties": {"x": {"type": "integer"}}, "additionalProperties": false});
        check_schema(&optional, false).unwrap();
        refused(optional, true, "every property");
        refused(json!({"type": "integer"}), true, "object root");
    }

    #[test]
    fn structural_tags_take_both_forms() {
        let old = json!({"type": "structural_tag", "triggers": ["<a>"],
                         "structures": [{"begin": "<a>", "schema": {"type": "object"}, "end": "</a>"}]});
        let tag = structural_tag(&old).unwrap();
        assert_eq!(tag, json!({"type": "structural_tag", "format": {"type": "triggered_tags", "triggers": ["<a>"], "tags": [
            {"type": "tag", "begin": "<a>", "end": "</a>", "content": {"type": "json_schema", "json_schema": {"type": "object"}}}]}}));
        assert_eq!(structural_tag(&tag).unwrap(), tag);
        for bad in [json!([]), json!({"format": 1}), json!({}), json!({"structures": 1, "triggers": []}),
                    json!({"structures": [{"begin": "<a>"}], "triggers": []})] {
            structural_tag(&bad).unwrap_err();
        }
    }
}
