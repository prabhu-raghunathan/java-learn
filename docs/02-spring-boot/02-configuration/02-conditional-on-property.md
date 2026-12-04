---
title: "@ConditionalOnProperty (Conditional Beans)"
sidebar_position: 2
---

:::tip[TL;DR (30-Second Interview Pitch)]
`@ConditionalOnProperty` tells Spring to register a bean **only if a configuration property has a given value**. Put it on a `@Component` (or a `@Bean` method) with `prefix`, `name`, `havingValue` and `matchIfMissing`; flip the property and the bean appears or disappears, with no code change. The condition is evaluated **once at startup**, while bean definitions are registered, so a disabled bean is never constructed, which keeps the context small and startup fast. Anything that injects such a bean must tolerate its absence (`required = false`, `Optional` or `ObjectProvider`).
:::

<PriorityKey />

:::info[Where this page sits]
**Before:** [Dynamic Bean Initialization](./01-dynamic-beans.md), which chose between implementations with a `@Bean` method and `@Value`.
**This page:** `@ConditionalOnProperty` (Concept && Coding lecture 9, typed slides and handwritten notes).
**Next:** [Profiles](./03-profiles.md), which switches whole sets of beans and property files per environment.
:::

## 🧭 Start Here

So far, every `@Component` on the classpath became a bean, whether or not you wanted it. The Dynamic Bean page solved one version of that with a hand-written `@Bean` method. This page covers the more declarative tool: put a *condition* on the bean itself. If the condition holds when the application starts, Spring registers the bean; if not, the class is simply ignored, as if it had no annotation.

The lecture motivates it with two situations. In the first you are **migrating** from MySQL to NoSQL and want exactly one of `MySQLConnection` or `NoSQLConnection` to exist at a time. In the second, **two applications share one common codebase** that contains both connection classes; application 1 needs only NoSQL and application 2 only MySQL, and neither should be forced to build, or even configure, the other. Both are answered by the same annotation and a line in `application.properties`.

The page walks through the problem, the four attributes of the annotation, how to inject a bean that may not exist, and when conditions are the right tool or the wrong one. The implementation section simulates the matching rules in plain Java so you can see each attribute's behaviour, including the edge cases the slides do not show.

| New concept | One-line meaning |
|---|---|
| **Conditional bean** | A bean registered only when a condition is true at startup |
| **`@ConditionalOnProperty`** | The condition "this property has this value" |
| **`prefix` / `name`** | Together they form the property key (`prefix.name`); `value` is an alias for `name` |
| **`havingValue`** | The value that makes the condition true |
| **`matchIfMissing`** | Whether the condition is true when the property is absent at all |
| **`@Autowired(required = false)`** | Inject if present, otherwise leave the field `null` |
| **`@PostConstruct`** | A method Spring calls once, right after the bean's dependencies are injected |

:::analogy[A light switch in the fuse box]
A bean with no condition is a lamp wired straight to the mains: it is always on. `@ConditionalOnProperty` is a lamp behind a switch in the fuse box. The switch is read when the building powers up; if it is off, the lamp is never even connected, so it draws no power and nobody can walk into a socket that is not there.
:::

## 🔴 1. The Problem: Every `@Component` Becomes a Bean

The lecture starts from code you already know. `MySQLConnection` and `NoSQLConnection` are both `@Component`s, and a `DBConnection` component autowires both and prints whether they are null in a `@PostConstruct` method. `@PostConstruct` deserves a precise definition: Spring calls the annotated method **only once, just after the bean's properties and dependencies have been injected**, which makes it the right place to check what was wired.

```java
@Component
public class MySQLConnection {
    MySQLConnection() { System.out.println("initialization of MySQLConnection Bean"); }
}

@Component
public class NoSQLConnection {
    NoSQLConnection() { System.out.println("initialization of NoSQLConnection Bean"); }
}

@Component
public class DBConnection {
    @Autowired MySQLConnection mySQLCon;
    @Autowired NoSQLConnection noSQLCon;

    @PostConstruct
    public void init() {
        System.out.println("DB Connection Bean Created with dependencies below:");
        System.out.println("is MySQLConnection object Null: " + Objects.isNull(mySQLCon));
        System.out.println("is NoSQLConnection object Null: " + Objects.isNull(noSQLCon));
    }
}
// initialization of MySQLConnection Bean
// initialization of NoSQLConnection Bean        <- both are always built
// DB Connection Bean Created with dependencies below:
// is MySQLConnection object Null: false
// is NoSQLConnection object Null: false
```

Both beans are created and both fields are filled, because component scanning registers every annotated class unconditionally. That is exactly what the two use cases cannot accept. In the migration case you pay for (and must configure, with URLs and credentials) a database you no longer use. In the shared-library case the application that has no NoSQL driver still tries to build `NoSQLConnection`, and may fail to start at all.

:::tip[🎯 Interview angle]
**"Why can't plain @Component handle a shared library where each application needs only some of the beans?"** Component scanning registers every annotated class, so every bean in the library is created in every application, with the cost and configuration that implies. A condition on the bean lets each application's configuration decide which beans exist.
:::

## 🔴 2. `@ConditionalOnProperty` and Its Four Attributes

The solution from the lecture puts the annotation next to `@Component` on each class and adds a property to `application.properties`:

```java title="MySQLConnection.java" showLineNumbers
@Component
@ConditionalOnProperty(prefix = "sqlconnection", value = "enabled", havingValue = "true", matchIfMissing = false)
public class MySQLConnection {
    MySQLConnection() { System.out.println("initialization of MySQLConnection Bean"); }
}
```

```java title="NoSQLConnection.java" showLineNumbers
@Component
@ConditionalOnProperty(prefix = "nosqlconnection", value = "enabled", havingValue = "true", matchIfMissing = false)
public class NoSQLConnection {
    NoSQLConnection() { System.out.println("initialization of NoSQLConnection Bean"); }
}
```

```properties title="application.properties"
sqlconnection.enabled=true
```

With that file, only `MySQLConnection` is created (`DBConnection` reports `MySQLConnection` not null and `NoSQLConnection` null). Remove the line, or set `nosqlconnection.enabled=true` instead, and the roles reverse.

The four numbered callouts on the slide map to the four attributes:

| # | Attribute | Meaning | In the example |
|---|---|---|---|
| 1 | `prefix` | The leading part of the property key; Spring adds a dot between prefix and name | `sqlconnection` |
| 2 | `name` (alias `value`) | The property name after the prefix; the full key is `prefix.name` | `enabled`, so the key is `sqlconnection.enabled` |
| 3 | `havingValue` | The value that makes the condition true; compared **case-insensitively** | `true` |
| 4 | `matchIfMissing` | What to do if the property is **not set at all**; default `false` | `false`, so no property means no bean |

Three details are worth knowing. First, `value` and `name` are **aliases**: the lecture writes `value = "enabled"`, and `name = "enabled"` means exactly the same. Second, if you **omit `havingValue`**, the condition is true for *any* value except `false`, so `feature.x=anything` enables the bean and `feature.x=false` disables it. Third, with `matchIfMissing = true` the bean is created when the property is absent, which gives you a bean that is **on by default** and is turned off only by an explicit `false`. That is how many starter libraries behave.

<RuleCard name="Key = prefix + dot + name; value compared to havingValue" tag="Conditional bean" why="Most surprises come from a mismatched key, a different value, or an absent property." remember="Key, value, then missing">

The bean exists only if the property `prefix.name` (a) is present and equals `havingValue` ignoring case, or (b) is absent and `matchIfMissing` is `true`. With no `havingValue`, any value except `false` matches. Write property names in lower-case, kebab-case form (`sqlconnection.enabled`, `db.mysql-enabled`) so that environment variables and relaxed binding also match.

</RuleCard>

```mermaid
flowchart TB
    A["Startup: Spring reads the property<br/>prefix.name"] --> B{"Property present?"}
    B -- "no" --> C{"matchIfMissing = true?"}
    C -- "yes" --> Y["Register the bean"]
    C -- "no" --> N["Skip the class: no bean"]
    B -- "yes" --> D{"havingValue given?"}
    D -- "yes" --> E{"Value equals havingValue<br/>(ignore case)?"}
    E -- "yes" --> Y
    E -- "no" --> N
    D -- "no" --> F{"Value is not false?"}
    F -- "yes" --> Y
    F -- "no" --> N
```

:::analogy[A guest list with a "walk-ins welcome" rule]
`havingValue` is the name that must be on the guest list. `matchIfMissing` is the door policy when there is no list at all: `true` means walk-ins are allowed in, `false` means nobody enters until a list is posted. Leaving out `havingValue` is a list that says "anyone except people marked *false*".
:::

:::tip[🎯 Interview angle]
**"How does @ConditionalOnProperty work and what does matchIfMissing do?"** Spring builds the key `prefix.name`, reads it from the environment at startup, and registers the bean only if the value equals `havingValue` (case-insensitive). `matchIfMissing` decides what happens when the property is absent: `false` (default) skips the bean, `true` creates it, giving an on-by-default feature that an explicit `false` turns off.
:::

## 🔴 3. Injecting a Bean That May Not Exist

Once a bean can be absent, every injection point that needs it has a new failure mode. In the lecture, `DBConnection` still declares two `@Autowired` fields. If one class is disabled, a plain `@Autowired` fails at startup with `NoSuchBeanDefinitionException` (wrapped in `UnsatisfiedDependencyException`), because Spring treats a missing required dependency as a configuration error. The slide's fix is the `required` attribute:

```java title="DBConnection.java" showLineNumbers
@Component
public class DBConnection {

    @Autowired(required = false)
    MySQLConnection mySQLCon;                 // stays null when the bean is disabled

    @Autowired(required = false)
    NoSQLConnection noSQLCon;

    @PostConstruct
    public void init() {
        System.out.println("DB Connection Bean Created with dependencies below:");
        System.out.println("is MySQLConnection object Null: " + Objects.isNull(mySQLCon));
        System.out.println("is NoSQLConnection object Null: " + Objects.isNull(noSQLCon));
    }
}
// with sqlconnection.enabled=true:
// initialization of MySQLConnection Bean
// DB Connection Bean Created with dependencies below:
// is MySQLConnection object Null: false
// is NoSQLConnection object Null: true
```

`required = false` works, but it leaves a nullable field that the rest of the class must check. Cleaner alternatives exist: **`Optional<MySQLConnection>`** as the injected type (empty when absent), **`ObjectProvider<MySQLConnection>`** (call `getIfAvailable()`), or **`@Autowired(required = false)` on a setter or constructor parameter** annotated `@Nullable`. For a constructor-injected class (the style recommended on the Dependency Injection page) prefer `Optional` or `ObjectProvider`; they say "this may be missing" in the type itself.

If the *consumer* of the bean is also optional, put the same condition on it, so that the whole chain appears or disappears together. A class that cannot work without `MySQLConnection` should carry the same `@ConditionalOnProperty` as `MySQLConnection`.

:::tip[🎯 Interview angle]
**"A conditional bean is disabled and another bean injects it. What happens?"** A normal `@Autowired` fails startup because the dependency is missing. Make the injection optional with `@Autowired(required = false)`, `Optional<T>` or `ObjectProvider<T>`, or put the same condition on the consumer so both are skipped together.
:::

## 🟠 4. Advantages, Disadvantages and Alternatives

The lecture lists the trade-offs, and they are exactly the points an interviewer expects.

| Advantages | Disadvantages |
|---|---|
| **Feature toggling** by configuration | **Misconfiguration** is easy: a typo in the key silently disables the bean |
| Avoids **cluttering the context** with unnecessary beans | **Code complexity** when overused: behaviour depends on many scattered properties |
| **Saves memory** (disabled beans are never created) | **Several beans with the same configuration** can be confusing (two classes keyed to one property) |
| **Shorter startup time** (fewer beans to build and wire) | **Complexity in managing** which combination of properties an environment needs |

Which tool should you reach for? Use the table below as a guide, and note that this page and the previous two overlap on purpose.

| Situation | Best tool |
|---|---|
| Per-request choice between implementations | Inject by `@Qualifier` or a `Map<String, T>` |
| Per-deployment choice needing real construction logic | `@Bean` method + `@Value` (previous page) |
| Simple on/off or enum switch for one bean | **`@ConditionalOnProperty`** |
| A whole environment (dev, qa, prod) with its own beans and property files | **`@Profile`** (next page) |
| Bean depends on a class or another bean being present | `@ConditionalOnClass` / `@ConditionalOnBean` / `@ConditionalOnMissingBean` |

:::tip[🎯 Interview angle]
**"When would you use @ConditionalOnProperty instead of @Profile?"** For a feature or a single switch (turn the cache, the metrics exporter or a database client on or off) that varies independently of the environment. `@Profile` groups beans and property files by environment; conditions toggle individual beans by an individual property.
:::

## ⚙️ Going Deeper (How Conditions Are Evaluated)

### 🔴 Evaluated at bean-definition time, once

Conditions are checked while Spring is **registering bean definitions** (component scanning and `@Configuration` processing), long before any bean is instantiated. A bean whose condition fails never gets a `BeanDefinition`, so it is invisible to the container. There is no re-evaluation: changing the property while the application runs does nothing until a restart.

### 🟠 `@Conditional` is the parent

`@ConditionalOnProperty` is a Spring Boot **meta-annotation** over the core Spring `@Conditional(OnPropertyCondition.class)`. `OnPropertyCondition` implements the `Condition` interface (`matches(context, metadata)`), reading the `Environment`. You can write your own `Condition` class and annotate beans with `@Conditional(MyCondition.class)` for any rule, such as "operating system is Linux".

### 🟠 The family of conditions

Auto-configuration is built from these: `@ConditionalOnClass` (a class is on the classpath), `@ConditionalOnMissingClass`, `@ConditionalOnBean` and **`@ConditionalOnMissingBean`** (the backbone of "back off if the user defined their own"), `@ConditionalOnExpression` (SpEL), `@ConditionalOnWebApplication`, `@ConditionalOnResource`. This is why adding a starter to `pom.xml` configures things, and why defining your own `DataSource` bean replaces the default one.

### 🟠 Where you can put it

On a `@Component` class (this page), on a `@Bean` method (only that bean is skipped), or on a whole `@Configuration` class (every `@Bean` inside is skipped together). For a group of related beans, conditioning the configuration class is the tidiest option.

### 🟡 Diagnosing: the conditions report

Start the application with `--debug` (or `debug=true`). Spring Boot prints a **CONDITIONS EVALUATION REPORT** listing which conditions matched and which did not, with the reason, for example "@ConditionalOnProperty (sqlconnection.enabled=true) did not find property 'sqlconnection.enabled'". This is the first thing to check when a bean you expect is missing.

:::danger[Interview Trap: "I set the property but the bean is still missing"]
The key must be exactly `prefix.name`, the value must equal `havingValue` (so `sqlconnection.enabled=yes` does **not** match `havingValue = "true"`), and the property source must be loaded (right profile file, right environment variable name). Because `matchIfMissing` defaults to `false`, an absent or misspelled key silently disables the bean rather than raising an error.
:::

## 💻 Java Implementation

:::tip[Run it yourself]
Block 1 is plain Java, compiled and run on JDK 21: it re-implements the matching rules (`prefix`, `name`, `havingValue`, `matchIfMissing`) so every outcome below is a real printout. Blocks 2 to 4 are the Spring Boot code from your notes; Spring and Maven could not be downloaded in the environment used to write this page, so run them in your project and compare with the comments.
:::

### 1. The matching rules, simulated

```java title="CondDemo.java" showLineNumbers
static boolean cond(Properties p, String prefix, String name, String having, boolean matchIfMissing) {
    String key = prefix.isEmpty() ? name : prefix + "." + name;
    String v = p.getProperty(key);
    if (v == null) return matchIfMissing;                          // property absent
    if (having.isEmpty()) return !v.equalsIgnoreCase("false");     // no havingValue: anything except false
    return v.equalsIgnoreCase(having);                             // otherwise: equal, ignoring case
}

// sqlconnection.enabled=true
//   initialization of MySQLConnection Bean
//   is MySQLConnection object Null: false      is NoSQLConnection object Null: true
// nosqlconnection.enabled=true
//   initialization of NoSQLConnection Bean
//   is MySQLConnection object Null: true       is NoSQLConnection object Null: false
// no property at all (matchIfMissing=false)
//   is MySQLConnection object Null: true       is NoSQLConnection object Null: true

// value=TRUE   vs havingValue=true : true      <- case-insensitive
// value=yes    vs havingValue=true : false
// missing, matchIfMissing=true     : true
// no havingValue, value=anything   : true
// no havingValue, value=false      : false
```

### 2. Without conditions: both beans exist

```java title="❌ both components always created" showLineNumbers
@Component
public class MySQLConnection { ... }

@Component
public class NoSQLConnection { ... }
// initialization of MySQLConnection Bean
// initialization of NoSQLConnection Bean
// is MySQLConnection object Null: false, is NoSQLConnection object Null: false
```

### 3. With conditions: only the enabled bean exists

```java title="✅ the same classes with conditions" showLineNumbers
@Component
// success-next-line
@ConditionalOnProperty(prefix = "sqlconnection", name = "enabled", havingValue = "true", matchIfMissing = false)
public class MySQLConnection { ... }

@Component
// success-next-line
@ConditionalOnProperty(prefix = "nosqlconnection", name = "enabled", havingValue = "true", matchIfMissing = false)
public class NoSQLConnection { ... }
// application.properties: sqlconnection.enabled=true  ->  only MySQLConnection is created
```

### 4. The failure when the consumer insists on the bean

```java title="❌ a required dependency on a disabled bean" showLineNumbers
@Component
public class DBConnection {
    @Autowired
    // error-next-line
    NoSQLConnection noSQLCon;            // ❌ nosqlconnection.enabled is not set, so no such bean
}
// UnsatisfiedDependencyException ... NoSuchBeanDefinitionException:
// No qualifying bean of type 'NoSQLConnection' available
```

```java title="✅ optional injection variants" showLineNumbers
@Autowired(required = false)
NoSQLConnection a;                                  // null when absent

@Autowired
Optional<NoSQLConnection> b;                        // Optional.empty() when absent

@Autowired
ObjectProvider<NoSQLConnection> c;                  // c.getIfAvailable() returns null when absent
```

## 🧪 Predict the Output

<Predict n="1" title="Property absent, matchIfMissing false" output="Both fields are null; no initialization lines">

```java
@ConditionalOnProperty(prefix = "sqlconnection", name = "enabled", havingValue = "true", matchIfMissing = false)
// application.properties has no sqlconnection.enabled and no nosqlconnection.enabled
```

With the property absent and `matchIfMissing = false`, neither condition holds, so neither bean exists (`is MySQLConnection object Null: true`, `is NoSQLConnection object Null: true`). `DBConnection` must use `required = false` or startup fails.

</Predict>

<Predict n="2" title="Uppercase value" output="The bean is created">

```properties
sqlconnection.enabled=TRUE
```

`havingValue = "true"` is compared ignoring case, so `TRUE`, `True` and `true` all match.

</Predict>

<Predict n="3" title="A value that looks truthy but is not true" output="The bean is not created">

```properties
sqlconnection.enabled=yes
```

`yes` is not equal to `true`, so the condition fails. Spring does not interpret truthiness; it compares strings.

</Predict>

<Predict n="4" title="matchIfMissing true" output="The bean is created even with no property">

```java
@ConditionalOnProperty(prefix = "feature", name = "audit", havingValue = "true", matchIfMissing = true)
```

When `feature.audit` is absent the condition is true, so the bean is on by default. Only an explicit `feature.audit=false` (or any other non-matching value) turns it off.

</Predict>

<Predict n="5" title="No havingValue" output="Created for anything except false">

```java
@ConditionalOnProperty(prefix = "feature", name = "audit")      // no havingValue
// feature.audit=anything  -> ?     feature.audit=false -> ?
```

Without `havingValue`, the condition matches any value except `false` (ignoring case). So `anything` creates the bean and `false` does not.

</Predict>

<Predict n="6" title="Required injection of a disabled bean" output="Startup fails: No qualifying bean of type NoSQLConnection available">

```java
@Autowired NoSQLConnection noSQLCon;      // nosqlconnection.enabled is not set
```

The bean was never registered, and a plain `@Autowired` requires it, so the context fails to start. Add `required = false`, use `Optional`, or condition the consumer as well.

</Predict>

## 🪜 Follow-up Ladder

<Ladder title="From conditional beans to auto-configuration">
<Rung q="What is @ConditionalOnProperty?">

An annotation that registers a bean only when a property has a given value, so features can be toggled from `application.properties` without code changes.

</Rung>
<Rung q="What do prefix, name, havingValue and matchIfMissing do?">

The key is `prefix.name`; the bean is created when its value equals `havingValue` (ignoring case), and `matchIfMissing` decides the outcome when the property is not set (default `false`).

</Rung>
<Rung q="What breaks when a conditional bean is disabled and something injects it?">

A required `@Autowired` fails startup. Use `required = false`, `Optional<T>`, `ObjectProvider<T>`, or apply the same condition to the consumer.

</Rung>
<Rung q="When is the condition evaluated, and can you flip it at runtime?">

Once, when bean definitions are registered at startup. A disabled class never becomes a bean, so changing the property needs a restart (or a refresh mechanism); it is not a runtime feature flag.

</Rung>
<Rung q="How does Spring Boot auto-configuration use this idea?">

Auto-configuration classes are guarded by `@Conditional` variants such as `@ConditionalOnClass` and `@ConditionalOnMissingBean`, so a starter configures a default only when its library is present and you have not defined your own bean. The `--debug` conditions report shows each decision.

</Rung>
</Ladder>

## 🚑 Production Scenarios

:::incident[Feature silently off in production]
**Symptom:** the audit trail works locally but produces nothing in production; no error in the logs.
**Why:** the audit bean uses `@ConditionalOnProperty(prefix = "feature", name = "audit", havingValue = "true")` with `matchIfMissing = false`. Production configuration used `feature.audits=true` (extra `s`), so the key never matched and the bean was never created.
**Fix:** correct the key; run with `--debug` once and read the conditions report to confirm the bean now matches.
**Prevention:** log or expose which optional beans are active at startup, add a smoke test that asserts the bean exists in each environment, and consider `matchIfMissing = true` for features that should be on by default.
:::

:::incident[Startup fails after turning off a database]
**Symptom:** after disabling the NoSQL connection in a shared library, one service fails with `NoSuchBeanDefinitionException` for `NoSQLConnection`.
**Why:** a class in that service still injects the disabled bean with a plain `@Autowired`.
**Fix:** make the injection optional (`ObjectProvider`) or put the same `@ConditionalOnProperty` on the consuming class.
**Prevention:** when adding a toggle to a shared bean, search for every injection point of its type, and give toggles a documented owner.
:::

:::incident[Too many toggles to reason about]
**Symptom:** a bug appears only in one environment and nobody can say which beans exist there.
**Why:** dozens of conditional beans keyed to scattered properties produce an unmanageable matrix of configurations.
**Fix:** group related beans under one `@Configuration` class with a single condition, and use profiles for whole-environment differences.
**Prevention:** keep toggles few, name them consistently, and print the active feature set at startup.
:::

## 🚨 Interview Gotchas & Edge Cases

:::warning[The Most Common Question]
**"How do you create a bean only when a property is set, and what are the attributes?"** `@ConditionalOnProperty(prefix, name, havingValue, matchIfMissing)`: key `prefix.name`, matched against `havingValue` ignoring case, and `matchIfMissing` (default `false`) for an absent property. Evaluated once at startup.
:::

- **`value` and `name` are aliases.** Either works.
- **`matchIfMissing` defaults to `false`.** A missing or misspelled key disables the bean silently.
- **No `havingValue` means any value except `false`.**
- **Comparison is case-insensitive string equality,** not boolean parsing: `yes` and `1` do not match `true`.
- **A plain `@Autowired` on a disabled bean fails startup.** Use `required = false`, `Optional` or `ObjectProvider`.
- **Evaluated at startup only.** Changing the file at runtime does nothing.
- **Put the condition on the `@Configuration` class** to toggle a group of beans together.
- **Use `--debug`** to read the conditions evaluation report.
- **Jakarta namespace:** in Spring Boot 3 `@PostConstruct` is `jakarta.annotation.PostConstruct`, not `javax`.

## ⚡ Essential Interview Recall

A one-screen revision list. Every point is explained in the chapters above.

**The annotation**
- 🔴 `@ConditionalOnProperty` creates a bean only if a property matches; the key is `prefix.name`; `value` is an alias of `name`.
- 🔴 `havingValue` is compared case-insensitively; without it, any value except `false` matches.
- 🔴 `matchIfMissing` (default `false`) decides when the property is absent; `true` makes the bean on by default.

**Consequences**
- 🔴 A disabled bean is never created: saves memory and startup time; a plain `@Autowired` on it fails startup.
- 🟠 Make injection optional with `required = false`, `Optional<T>` or `ObjectProvider<T>`; or condition the consumer too.
- 🟠 Disadvantages: misconfiguration, complexity when overused, confusing multiple beans on one property, hard to manage.

**Internals and neighbours**
- 🟠 Meta-annotation over `@Conditional`/`Condition`; evaluated while registering bean definitions, once.
- 🟡 Family: `@ConditionalOnClass`, `@ConditionalOnBean`, `@ConditionalOnMissingBean`; `--debug` prints the conditions report.
- 🟠 Use `@Profile` for whole environments, conditions for individual toggles.

:::speak[How do you create a bean only when a feature is enabled?]
I put ConditionalOnProperty on the bean. It takes a prefix and a name, which together form the property key, a havingValue, and matchIfMissing. For example prefix sqlconnection, name enabled, havingValue true, and then sqlconnection dot enabled equals true in application dot properties creates the bean. The value is compared ignoring case, and if I leave out havingValue any value except false matches. MatchIfMissing defaults to false, so an absent or misspelled property silently disables the bean; setting it to true makes the feature on by default. The condition is evaluated once at startup while bean definitions are registered, so a disabled bean is never constructed, which saves memory and startup time, but it also means a required Autowired on that bean fails startup. I handle that with required equals false, Optional, or ObjectProvider, or by putting the same condition on the consumer. It is the right tool for individual feature toggles, such as one database client being on in one application and off in another; for whole environments I use profiles. When a bean I expect is missing, I start with the debug flag and read the conditions report.
:::
