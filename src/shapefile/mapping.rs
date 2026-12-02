use std::str::FromStr;

#[derive(Debug, PartialEq)]
pub enum Operator {
    Equal,
    NotEqual,
}

/// A condition that is used to filter the records in the vectorconf file
#[derive(Debug, PartialEq)]
pub struct Condition {
    pub operator: Operator,
    pub key: String,
    pub value: String,
}

/// Each mapping represents one line in the vectorconf file
#[derive(Debug, PartialEq)]
pub struct Mapping {
    /// The ISOM code that this mapping maps the shape to
    pub isom: String,
    /// The conditions that must be met for this mapping to be applied
    pub conditions: Vec<Condition>,
}

impl FromStr for Mapping {
    type Err = String;

    fn from_str(line: &str) -> Result<Self, Self::Err> {
        let mut sections = line.trim().split('|');
        let (Some(_description), Some(isom), Some(conditions_text)) =
            (sections.next(), sections.next(), sections.next())
        else {
            let section_count = line.trim().split('|').count();
            return Err(format!(
                "vectorconf line does not contain 3 sections separated by '|', it has {}: {}",
                section_count, line
            ));
        };
        if sections.next().is_some() {
            let section_count = line.trim().split('|').count();
            return Err(format!(
                "vectorconf line does not contain 3 sections separated by '|', it has {}: {}",
                section_count, line
            ));
        }
        if isom.is_empty() {
            return Err(format!("ISOM code most not be empty: {line}"));
        }

        let conditions: Vec<Condition> = conditions_text
            .split('&')
            .map(|param| {
                let (operator, key_value) = if let Some(pair) = param.split_once("!=") {
                    (Operator::NotEqual, pair)
                } else if let Some(pair) = param.split_once('=') {
                    (Operator::Equal, pair)
                } else {
                    return Err(format!(
                        "Condition does not contain a valid operator: {param}"
                    ));
                };
                Ok(Condition {
                    operator,
                    key: key_value.0.trim().to_string(),
                    value: key_value.1.trim().to_string(),
                })
            })
            .collect::<Result<Vec<_>, Self::Err>>()?;

        Ok(Self {
            isom: isom.to_string(),
            conditions,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_mapping_from_str_invalid_no_isom() {
        let line = "description||key1=value1";
        let mapping = Mapping::from_str(line);
        assert!(mapping.is_err());
    }

    #[test]
    fn test_mapping_from_str_invalid_no_conditions() {
        let line = "description|306|";
        let mapping = Mapping::from_str(line);
        assert!(mapping.is_err());
    }

    #[test]
    fn test_mapping_from_str_valid_single() {
        let line = "description|306|key1=value1";
        let mapping = Mapping::from_str(line).unwrap();
        let expected = Mapping {
            isom: "306".to_string(),
            conditions: vec![Condition {
                operator: Operator::Equal,
                key: "key1".to_string(),
                value: "value1".to_string(),
            }],
        };
        assert_eq!(mapping, expected);
    }

    #[test]
    fn test_mapping_from_str_valid_two() {
        let line = "description|306|key1=value1&key2!=value2";
        let mapping = Mapping::from_str(line).unwrap();
        let expected = Mapping {
            isom: "306".to_string(),
            conditions: vec![
                Condition {
                    operator: Operator::Equal,
                    key: "key1".to_string(),
                    value: "value1".to_string(),
                },
                Condition {
                    operator: Operator::NotEqual,
                    key: "key2".to_string(),
                    value: "value2".to_string(),
                },
            ],
        };
        assert_eq!(mapping, expected);
    }

    #[test]
    fn test_mapping_from_str_valid_more() {
        let line = "description|306|key1=value1&key2!=value2&key3=value3";
        let mapping = Mapping::from_str(line).unwrap();
        let expected = Mapping {
            isom: "306".to_string(),
            conditions: vec![
                Condition {
                    operator: Operator::Equal,
                    key: "key1".to_string(),
                    value: "value1".to_string(),
                },
                Condition {
                    operator: Operator::NotEqual,
                    key: "key2".to_string(),
                    value: "value2".to_string(),
                },
                Condition {
                    operator: Operator::Equal,
                    key: "key3".to_string(),
                    value: "value3".to_string(),
                },
            ],
        };
        assert_eq!(mapping, expected);
    }

    #[test]
    fn test_mapping_from_str_invalid() {
        let line = "306|key1=value1&key2!=value2";
        let result = Mapping::from_str(line);
        assert!(result.is_err());
    }

    #[test]
    fn test_mapping_from_str_invalid_operator() {
        let line = "description|306|key1=value1&key2>value2";
        let result = Mapping::from_str(line);
        assert!(result.is_err());
    }

    #[test]
    fn test_mapping_from_str_missing_sections() {
        let line = "306|key1=value1";
        let result = Mapping::from_str(line);
        assert!(result.is_err());
    }

    #[test]
    fn test_mapping_from_str_empty_line() {
        let line = "";
        let result = Mapping::from_str(line);
        assert!(result.is_err());
    }

    #[test]
    fn test_mapping_from_str_extra_sections() {
        let line = "description|306|key1=value1&key2!=value2|extra";
        let result = Mapping::from_str(line);
        assert!(result.is_err());
    }

    /// Make sure the bundled osm.txt file can be parsed
    #[test]
    fn test_mapping_from_str_osm() {
        let lines = include_str!("../../osm.txt");
        for line in lines.lines() {
            Mapping::from_str(line).unwrap();
        }
    }

    /// Make sure the bundled fastighetskartan.txt file can be parsed
    #[test]
    fn test_mapping_from_str_fastighetskartan() {
        let lines = include_str!("../../fastighetskartan.txt");
        for line in lines.lines() {
            Mapping::from_str(line).unwrap();
        }
    }
}
