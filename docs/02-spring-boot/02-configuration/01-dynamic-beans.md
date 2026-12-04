---
title: "Dynamic Bean Initialization (@Bean and @Value)"
sidebar_position: 1
---

:::tip[TL;DR (30-Second Interview Pitch)]
When an interface has several implementations and every one is a `@Component`, Spring cannot pick one and startup fails. You can pick by hand with `@Qualifier`, but that hard-codes the choice into your code. **Dynamic bean initialization** moves the choice into configuration: a `@Configuration` class exposes one `@Bean` method that reads a property with `@Value` and returns the right implementation. Change `application.properties` (or an environment variable), restart, and a different bean is wired, with no code change.
:::

<PriorityKey />

:::info[Where this page sits]
**Before:** [Bean Scopes](../01-core-container/06-bean-scopes.md) and [Dependency Injection](../01-core-container/05-dependency-injection.md), where the ambiguity error and `@Qualifier` were introduced.
**This page:** Dynamic Bean Initialization (Concept && Coding lecture 8, typed slides and handwritten notes). It opens the Configuration group.
**Next:** [@ConditionalOnProperty](./02-conditional-on-property.md), which creates or skips a bean declaratively from a property.
:::

## 🧭 Start Here

Real applications often have one interface and several ways to fulfil it: an `Order` that can be an online order or an offline order, a `PaymentGateway` that can be Stripe or Razorpay, a `Notifier` that can be email or SMS. Writing each implementation as a `@Component` is natural, but then a single `@Autowired Order order` has two candidates and Spring stops with an ambiguity error. The Dependency Injection page showed that `@Primary` and `@Qualifier` resolve this.

This page asks the next question: **who decides which implementation is used, and when?** With `@Qualifier` the decision is baked into the source code. With a `@Bean` method driven by `@Value` the decision is read from configuration when the application starts. The page walks through the problem, the hard-coded solution, the dynamic solution, a deeper look at `@Value`, and finally when each approach is the right one.

| New concept | One-line meaning |
|---|---|
| **`@Configuration`** | A class whose `@Bean` methods tell Spring how to build beans |
| **`@Bean`** | A method whose return value is registered as a bean; the method name is the bean name |
| **`@Value`** | Injects a value from a property, environment variable or literal into a field or parameter |
| **Placeholder `${key}`** | Reads the property named `key`; `${key:default}` supplies a fallback |
| **Dynamic initialization** | Choosing which object to build at startup from configuration, not from code |
| **`application.properties`** | The default external configuration file read by Spring Boot |

:::analogy[A restaurant menu board versus a hard-wired kitchen]
Using `@Qualifier` is like a chef who has "make the pasta" painted on the kitchen wall: to change the dish you repaint the wall. Dynamic initialization is a note on the order slip: the kitchen reads it each morning and cooks whatever it says, with no repainting.
:::

## 🔴 1. The Problem: Two Implementations, One Injection Point

Suppose the interface `Order` has two implementations, `OnlineOrder` and `OfflineOrder`, and a controller needs an `Order`. If both implementations are annotated with `@Component`, the container registers two beans of type `Order`, named `onlineOrder` and `offlineOrder` after their classes. When the controller declares `@Autowired Order order`, Spring searches by type, finds two matches, and has no rule to choose, so the application fails at startup.

```java
public interface Order { void createOrder(); }

@Component
public class OnlineOrder implements Order {
    public OnlineOrder() { System.out.println("Online Order Initialized"); }
    public void createOrder() { System.out.println("created Online Order"); }
}

@Component
public class OfflineOrder implements Order {
    public OfflineOrder() { System.out.println("Offline Order Initialized"); }
    public void createOrder() { System.out.println("created Offline Order"); }
}
```

The failure is `UnsatisfiedDependencyException` caused by `NoUniqueBeanDefinitionException: expected single matching bean but found 2: onlineOrder,offlineOrder` (this exact message was reproduced on the Dependency Injection page). Notice also that *both* constructors run at startup, because both are eager singletons: two objects are built even though a request needs only one.

:::tip[🎯 Interview angle]
**"You have two implementations of an interface, both annotated with @Component, and you inject the interface. What happens?"** Spring finds two candidates of that type and fails at startup with `NoUniqueBeanDefinitionException` (wrapped in `UnsatisfiedDependencyException`). You resolve it with `@Primary`, `@Qualifier`, or by building the right bean in a `@Bean` method.
:::

## 🔴 2. Solution 1: Qualify Both and Choose in Code

The first fix from the lecture keeps both beans and injects **both**, naming them with `@Qualifier`. The controller then decides at request time, here from a `@RequestParam`:

```java title="OrderController.java (static choice)" showLineNumbers
@RestController
@RequestMapping("/api/")
public class OrderController {

    @Autowired
    @Qualifier("onlineOrder")
    Order onlineOrder;

    @Autowired
    @Qualifier("offlineOrder")
    Order offlineOrder;

    @PostMapping("/createOrder")
    public ResponseEntity<String> createOrder(@RequestParam boolean isOnlineOrder) {
        if (isOnlineOrder) {
            onlineOrder.createOrder();
        } else {
            offlineOrder.createOrder();
        }
        return ResponseEntity.ok("done");
    }
}
```

This works and is perfectly reasonable when **the choice really is per request** (one caller wants online, the next wants offline). Its costs are visible, though. The controller knows every implementation by name, so adding a third `Order` means editing the controller; both objects are always constructed; and the decision logic (`if`) lives in business code. One correction to the lecture's slide: a bean name defaults to the class name with a lower-case first letter (`onlineOrder`), so the qualifier strings must match that (or an explicit name given in `@Component("...")`); mismatched names fail with "No qualifying bean".

A second correction: an optional primitive `@RequestParam boolean isOnlineOrder` that the caller omits causes a 500 error, because `null` cannot become a primitive. Give it `required = false, defaultValue = "false"`, or use `Boolean`.

:::tip[🎯 Interview angle]
**"How can you choose between two implementations without @Primary?"** Name each bean and inject it with `@Qualifier`, selecting at runtime in the calling code. It is fine for a per-request choice, but it couples the caller to every implementation.
:::

## 🔴 3. Solution 2: One `@Bean` Method Driven by `@Value`

Sometimes the choice is not per request but **per deployment**: production uses one implementation, a test environment another. Then the caller should not know implementations exist at all. The dynamic solution has three parts.

**Part 1: make the implementations plain classes.** Remove `@Component` from `OnlineOrder` and `OfflineOrder`. They are no longer discovered by component scanning, so Spring does not build them on its own and there is no ambiguity.

**Part 2: a configuration class builds exactly one.** A class annotated `@Configuration` holds a `@Bean` method. Its return type is `Order`, so the bean registered is an `Order`; its body decides which concrete class to return from a boolean read with `@Value`:

```java title="AppConfig.java" showLineNumbers
@Configuration
public class AppConfig {

    @Bean
    public Order createOrderBean(@Value("${isOnlineOrder}") boolean isOnlineOrder) {
        // highlight-next-line
        if (isOnlineOrder) {
            return new OnlineOrder();
        }
        return new OfflineOrder();
    }
}
```

**Part 3: the value lives in configuration.**

```properties title="application.properties"
isOnlineOrder=false
```

Now the controller injects a single `Order` and has no `if`:

```java title="OrderController.java (dynamic choice)" showLineNumbers
@RestController
@RequestMapping("/api/")
public class OrderController {

    @Autowired
    Order order;                         // exactly one Order bean exists

    @PostMapping("/createOrder")
    public ResponseEntity<String> createOrder() {
        order.createOrder();
        return ResponseEntity.ok("done");
    }
}
```

At startup the log shows `Offline Order Initialized` (only one object is built, not two), and calling `POST /api/createOrder` prints `created Offline Order`. Change the property to `true`, restart, and the log shows `Online Order Initialized` and `created Online Order`, with no code change. The bean's name is the **method name** (`createOrderBean`) unless you write `@Bean("order")`, and the dependency is resolved by type, so the controller needs no qualifier.

How does it work? During startup Spring processes `@Configuration` classes, calls each `@Bean` method **once** (singleton scope by default), and registers the returned object as a bean. Before calling the method it resolves each parameter, and `@Value("${isOnlineOrder}")` is resolved against the `Environment` (property sources) and converted to a `boolean`. By the time the controller is created, the bean already exists.

<RuleCard name="@Bean method chooses; the caller stays ignorant" tag="Dynamic bean" why="Moving the choice out of the caller removes coupling to implementations and constructs only the needed object." remember="Config decides, code just injects">

Declare the implementations without `@Component`, return the right one from a `@Bean` method on a `@Configuration` class, read the switch with `@Value`, and inject only the interface. The choice is made **once at startup**.

</RuleCard>

:::analogy[A railway points lever]
The controller is a train that always drives down the same track. The `@Bean` method is the points lever at the junction, set by the signaller (the property file) before the train leaves. The train never decides; it just arrives where the points were set.
:::

:::tip[🎯 Interview angle]
**"How do you pick an implementation based on a property?"** Define a `@Configuration` class with a `@Bean` method that takes the property through `@Value` and returns the matching implementation; the implementations are plain classes, not components. The controller injects the interface and gets whichever one the configuration selected at startup. For simple on/off cases `@ConditionalOnProperty` does the same declaratively.
:::

## 🔴 4. `@Value` in Depth

`@Value` injects a value into a field, a constructor or method parameter, or a `@Bean` method parameter. The lecture lists three sources, and a few related forms matter in interviews.

| Form | Example | Meaning |
|---|---|---|
| Inline literal | `@Value("false")` | The literal text is converted to the target type |
| Property placeholder | `@Value("${isOnlineOrder}")` | Reads the property from `application.properties`, YAML, command line or environment |
| Placeholder with default | `@Value("${paymentMode:CARD}")` | Uses `CARD` when the property is absent |
| Environment variable | `@Value("${JAVA_HOME}")` | Environment variables are a property source too |
| SpEL expression | `@Value("#{2 * 30}")` | A Spring Expression Language expression, evaluated at injection |

Three details are worth remembering. First, **a missing property with no default fails the application at startup** with `Could not resolve placeholder 'paymentMode' in value "${paymentMode}"`, which is good: a misconfiguration is caught immediately rather than at the first request. Second, the value is **type-converted** (`"false"` to `boolean`, `"30"` to `int`), and a value that cannot convert fails startup too. Third, **property sources have an order**: command-line arguments override environment variables, which override `application.properties` (packaged in the jar). That precedence is how the same jar behaves differently in each environment.

For environment variables the canonical Spring Boot form is **relaxed binding**: the property `is-online-order` can be supplied as `IS_ONLINE_ORDER`. This works reliably with `@ConfigurationProperties` and `Environment`, so many teams prefer kebab-case property names (`is-online-order=false`) in files and upper-case with underscores in the environment.

The same page's limits: `@Value` is **resolved once, when the bean is created**. Changing the file afterwards does nothing until the application restarts (or the bean is rebuilt, for example with Spring Cloud's `@RefreshScope`).

:::danger[Interview Trap: "I changed the property but nothing happened"]
`@Value` and the `@Bean` method run at startup. The chosen object is a singleton that lives until the context closes. To switch implementations at runtime you need a different design: inject all implementations (`Map<String, Order>` keyed by bean name, or `List<Order>`) and select per call, or use a refreshable scope.
:::

:::tip[🎯 Interview angle]
**"What does @Value do, and what happens if the property is missing?"** It injects a value from a property source, environment variable or literal, converting to the target type. Without a default the app fails at startup with "Could not resolve placeholder"; `${key:default}` supplies a fallback. It is resolved once at bean creation, so changes need a restart.
:::

## 🟠 5. Which Approach When?

| Question | `@Qualifier` / injected both | `@Primary` | `@Bean` + `@Value` | `@ConditionalOnProperty` |
|---|---|---|---|---|
| Who decides? | Calling code, per call | The default, fixed in code | Configuration, at startup | Configuration, at startup |
| Objects built | All of them | All of them | **Only the chosen one** | Only the chosen one |
| Caller knows implementations? | Yes | No | No | No |
| Add a new implementation | Edit caller | Maybe | Edit the `@Bean` method | Add a class with the condition |
| Best for | Choice differs per request | A sensible default with exceptions | Per-deployment choice with logic | Simple on/off or enum switch |

A reasonable rule: **choose per call → inject by name or a `Map`; choose per environment → configuration.** Inside configuration, an explicit `@Bean` method is best when the construction needs real logic (arguments, several properties), while a conditional annotation is cleaner for a simple switch.

:::tip[🎯 Interview angle]
**"@Qualifier, @Primary or a @Bean method: how do you choose?"** `@Primary` sets a default, `@Qualifier` selects explicitly where it is injected, and a `@Bean` method moves the decision into configuration so only the needed object is built. I use configuration when the choice differs per environment and injection by name when it differs per request.
:::

## ⚙️ Going Deeper (Configuration Internals)

### 🔴 `@Configuration` and CGLIB proxying

A class annotated `@Configuration` is subclassed by Spring with CGLIB (in "full" mode), so that **calling one `@Bean` method from another returns the existing singleton** instead of creating a second object. With `@Configuration(proxyBeanMethods = false)` (lite mode) there is no proxy, which starts faster, but inter-method calls then create new instances. For a method that takes everything as parameters, as here, this does not matter.

### 🟠 `@Bean` versus `@Component`

`@Component` marks **your own class** for component scanning. `@Bean` is a factory method, so it is the way to register **third-party classes** you cannot annotate (a `RestTemplate`, `ObjectMapper`, a connection pool) or objects whose construction needs logic. Both register beans; `@Bean` gives full control of creation.

### 🟠 Bean name and lifecycle

The bean name is the **method name** unless you give one (`@Bean("order")`). Lifecycle callbacks work through `@Bean(initMethod = "...", destroyMethod = "...")`, and `@PostConstruct`/`@PreDestroy` on the class still apply. For `@Bean` methods, Spring infers `close` or `shutdown` as the destroy method by default.

### 🟡 Environment, property sources and profiles

`@Value` resolves through the `Environment`. The usual order, high to low, is command-line arguments, `SPRING_APPLICATION_JSON`, OS environment variables, profile-specific files (`application-prod.properties`), then `application.properties`. Profiles (`spring.profiles.active=prod`) let each environment load its own file, which is the normal home for a switch such as `isOnlineOrder`. `@Value` is fine for a handful of values; for a group of related settings prefer typed `@ConfigurationProperties`, which also validates them.

## 💻 Java Implementation

:::tip[Run it yourself]
Block 1 is plain Java, compiled and run on JDK 21: it simulates the property file, the `${key}` and `${key:default}` resolution and the `@Bean` selection, so the log lines can be seen. Blocks 2 to 4 are the Spring Boot code from your notes; Spring and Maven could not be downloaded in the environment used to write this page, so run them in your project (port 8090 in the notes) and compare with the comments.
:::

### 1. Simulating property resolution and the `@Bean` choice

```java title="DynamicDemo.java" showLineNumbers
static String resolve(String expr, Properties props) {          // handles ${key} and ${key:default}
    Matcher m = Pattern.compile("\\$\\{([^:}]+)(?::([^}]*))?}").matcher(expr);
    if (!m.matches()) return expr;                                // inline literal
    String v = props.getProperty(m.group(1));
    if (v != null) return v;
    if (m.group(2) != null) return m.group(2);                    // default
    throw new IllegalArgumentException("Could not resolve placeholder '" + m.group(1) + "' in value \"" + expr + "\"");
}

static Order createOrderBean(boolean isOnlineOrder) {             // the @Bean method
    return isOnlineOrder ? new OnlineOrder() : new OfflineOrder();
}

Properties props = new Properties();
props.setProperty("isOnlineOrder", "false");                      // application.properties
Order order = createOrderBean(Boolean.parseBoolean(resolve("${isOnlineOrder}", props)));
// startup: Offline Order Initialized      <- only ONE object is built
order.createOrder();                                              // POST /api/createOrder -> created Offline Order

System.out.println(resolve("false", props));                      // inline literal  : false
System.out.println(resolve("${isOnlineOrder}", props));           // placeholder     : false
System.out.println(resolve("${paymentMode:CARD}", props));        // with default    : CARD
resolve("${paymentMode}", props);
// Could not resolve placeholder 'paymentMode' in value "${paymentMode}"

props.setProperty("isOnlineOrder", "true");                       // flip the property, run again
// Online Order Initialized, then created Online Order            <- same code, different bean
```

### 2. The ambiguity error with two `@Component` implementations

```java title="❌ both are components" showLineNumbers
@Component
public class OnlineOrder implements Order { ... }

@Component
public class OfflineOrder implements Order { ... }

@RestController
public class OrderController {
    @Autowired
    // error-next-line
    Order order;                         // ❌ two candidates: onlineOrder, offlineOrder
}
// UnsatisfiedDependencyException ... NoUniqueBeanDefinitionException:
// expected single matching bean but found 2: onlineOrder,offlineOrder
```

### 3. Solution 1: both injected with `@Qualifier`

```java title="OrderController.java" showLineNumbers
@Autowired @Qualifier("onlineOrder")  Order onlineOrder;
@Autowired @Qualifier("offlineOrder") Order offlineOrder;

@PostMapping("/createOrder")
public ResponseEntity<String> createOrder(
        @RequestParam(required = false, defaultValue = "false") boolean isOnlineOrder) {
    if (isOnlineOrder) onlineOrder.createOrder(); else offlineOrder.createOrder();
    return ResponseEntity.ok("done");
}
// startup: Online Order Initialized AND Offline Order Initialized (both built)
// POST /api/createOrder?isOnlineOrder=false -> created Offline Order
```

### 4. Solution 2: `@Bean` + `@Value` (plain classes, one injection)

```java title="✅ the dynamic solution" showLineNumbers
// OnlineOrder / OfflineOrder: plain classes, NO @Component

@Configuration
public class AppConfig {
    @Bean
    public Order createOrderBean(@Value("${isOnlineOrder}") boolean isOnlineOrder) {
        // success-next-line
        return isOnlineOrder ? new OnlineOrder() : new OfflineOrder();
    }
}
// application.properties: isOnlineOrder=false
// startup: Offline Order Initialized (only one)   POST /api/createOrder -> created Offline Order
```

## 🧪 Predict the Output

<Predict n="1" title="Two components, one injection point" output="Startup fails: NoUniqueBeanDefinitionException, found 2: onlineOrder,offlineOrder">

```java
@Component class OnlineOrder implements Order { }
@Component class OfflineOrder implements Order { }
@Autowired Order order;
```

Spring resolves by type and finds two matching beans. With no `@Primary` or `@Qualifier` and no field name that matches a bean name (`order` is neither), it cannot choose, so the application does not start.

</Predict>

<Predict n="2" title="Which constructors run with Solution 1?" output="Both: Online Order Initialized and Offline Order Initialized at startup">

```java
@Autowired @Qualifier("onlineOrder")  Order a;
@Autowired @Qualifier("offlineOrder") Order b;
```

Both implementations are singleton components created eagerly, so both constructors run at startup even though a request uses only one.

</Predict>

<Predict n="3" title="Solution 2 with isOnlineOrder=false" output="Offline Order Initialized at startup, created Offline Order on the POST">

```java
@Bean Order createOrderBean(@Value("${isOnlineOrder}") boolean b) {
    return b ? new OnlineOrder() : new OfflineOrder();
}
```

Only the `@Bean` method builds an object, and it returns `OfflineOrder`, so only that constructor runs. The controller's single `Order` is that object.

</Predict>

<Predict n="4" title="Flip the property" output="Online Order Initialized, then created Online Order (after a restart)">

```properties
isOnlineOrder=true
```

The method runs again on the next startup with `true`, so it returns `OnlineOrder`. The code did not change; only the configuration did.

</Predict>

<Predict n="5" title="A missing property with no default" output="Startup fails: Could not resolve placeholder 'paymentMode' in value ${paymentMode}">

```java
@Value("${paymentMode}") String mode;
```

A placeholder that cannot be resolved aborts startup, which surfaces the misconfiguration immediately. Writing `${paymentMode:CARD}` would instead give `CARD`.

</Predict>

<Predict n="6" title="Editing the file while the app runs" output="No change until restart">

```properties
# edited while running: isOnlineOrder=true
```

The `@Bean` method ran once at startup and its result is a singleton, so the live application keeps the old object. A restart (or a refreshable scope) is required.

</Predict>

## 🪜 Follow-up Ladder

<Ladder title="From ambiguity to configuration-driven beans">
<Rung q="Two classes implement an interface and both are @Component. What happens when you inject the interface?">

Spring finds two beans of that type and fails at startup with `NoUniqueBeanDefinitionException`, wrapped in `UnsatisfiedDependencyException`.

</Rung>
<Rung q="How do you fix it?">

Mark one `@Primary` as the default, or inject with `@Qualifier("beanName")`, or inject by matching the field name to the bean name. All three resolve the ambiguity in code.

</Rung>
<Rung q="How would you choose the implementation from a property instead?">

Make the implementations plain classes, add a `@Configuration` class with a `@Bean` method returning the interface type, take the property with `@Value`, and return the matching implementation. Inject only the interface.

</Rung>
<Rung q="What are the differences between @Value and @ConfigurationProperties, and how do defaults work?">

`@Value` injects single values with `${key:default}` fallbacks and SpEL; it is resolved per injection point. `@ConfigurationProperties` binds a whole prefix to a typed object, supports relaxed binding and validation, and is better for groups of settings.

</Rung>
<Rung q="The choice must change at runtime without a restart. Now what?">

Do not rely on a startup-time `@Bean`. Inject every implementation as `Map<String, Order>` (or `List<Order>`) and choose per call from a current value, or put the bean in a refreshable scope such as Spring Cloud `@RefreshScope` and trigger a refresh.

</Rung>
</Ladder>

## 🚑 Production Scenarios

:::incident[Application will not start after adding a second implementation]
**Symptom:** a new `SmsNotifier implements Notifier` is merged and the service fails at startup with `NoUniqueBeanDefinitionException`.
**Why:** both `EmailNotifier` and `SmsNotifier` are `@Component`, and an existing class injects `Notifier` without a qualifier.
**Fix:** decide how the choice is made: `@Primary` on the default, `@Qualifier` at the injection point, or move selection into a `@Bean` method driven by a property.
**Prevention:** when introducing a second implementation of an interface, search for every injection point of that interface and run the application context test in CI.
:::

:::incident[Wrong implementation in production]
**Symptom:** production processes offline orders although the team believes it is online; the logs say `Offline Order Initialized`.
**Why:** `isOnlineOrder` was set in `application.properties` but the deployment did not override it, and the environment variable had the wrong name (`isOnlineOrder` instead of the relaxed form).
**Fix:** set the property the way Spring expects (for example `IS_ONLINE_ORDER=true` with a kebab-case property) or pass `--is-online-order=true`; verify with the startup log or an actuator `/env` check.
**Prevention:** log the selected implementation at startup, keep a profile file per environment, and test the production property source in a smoke test.
:::

:::incident[Typo in a property name stops the whole service]
**Symptom:** a release fails to start with `Could not resolve placeholder 'paymentMode'`.
**Why:** the property was renamed in the file but one `@Value` still used the old key and no default.
**Fix:** align the key, or add a safe default `${paymentMode:CARD}` where a default is correct.
**Prevention:** prefer `@ConfigurationProperties` with validation for groups of settings, and treat startup failure as the desired early warning rather than adding blanket defaults.
:::

## 🚨 Interview Gotchas & Edge Cases

:::warning[The Most Common Question]
**"Two implementations of an interface exist. How do you tell Spring which one to inject, and how can that decision come from configuration?"** `@Primary` and `@Qualifier` choose in code; a `@Configuration` class with a `@Bean` method reading `@Value` chooses from configuration at startup, building only the selected object.
:::

- **Remove `@Component` from the implementations** when a `@Bean` method creates them, or the ambiguity (and double construction) returns.
- **The `@Bean` method name is the bean name.** Use `@Bean("name")` for a different one.
- **`@Value` is resolved once.** Changing the file needs a restart.
- **A missing placeholder fails startup** unless you give `${key:default}`.
- **Primitive `@RequestParam` that is omitted gives a 500.** Use `required = false, defaultValue`, or a wrapper type.
- **Qualifier strings must match bean names** (class name with lower-case first letter by default).
- **`@Value` on a static field is ignored.** Inject through an instance field or setter.
- **Prefer `@ConfigurationProperties` for groups of settings.** It is typed and validated.
- **`@Configuration` classes are proxied;** calling `@Bean` methods from each other returns the singleton unless `proxyBeanMethods = false`.

## ⚡ Essential Interview Recall

A one-screen revision list. Every point is explained in the chapters above.

**The problem and the code-level fixes**
- 🔴 Two `@Component` implementations plus one injection point gives `NoUniqueBeanDefinitionException`; both objects are also built at startup.
- 🔴 `@Qualifier("onlineOrder")` (or `@Primary`) chooses in code; the caller depends on the choice.

**The dynamic fix**
- 🔴 Plain classes + `@Configuration` + `@Bean` method + `@Value("${isOnlineOrder}")` returns one implementation; the controller injects the interface only.
- 🔴 The choice is made **once at startup**; changing the file needs a restart.
- 🟠 Only the selected object is constructed (the log shows one initialization line).

**`@Value`**
- 🔴 Sources: property files, environment variables, literals; `${key:default}` for a default; `#{...}` is SpEL.
- 🟠 Missing placeholder with no default fails startup (`Could not resolve placeholder`).
- 🟡 For groups of properties use `@ConfigurationProperties`; for runtime switching use a `Map` of beans or `@RefreshScope`.

:::speak[How do you choose between implementations from configuration?]
If two classes implement the same interface and both are components, Spring finds two candidates and fails with NoUniqueBeanDefinitionException. I can resolve it in code with Primary or Qualifier, but then the calling class is tied to a decision. When the choice is per environment, I move it into configuration. I make the implementations plain classes, write a Configuration class with a Bean method whose return type is the interface, and read a property with the Value annotation, like dollar brace isOnlineOrder. The method returns the online or offline implementation, so only one object is created, and the controller just injects the interface. Changing application dot properties, or an environment variable, and restarting swaps the implementation with no code change. Two things to remember: the value is resolved once at startup, so a runtime switch needs a different design such as injecting a map of beans, or a refresh scope; and a missing property without a default fails the startup, which is a useful early warning. For a simple on or off switch I would use ConditionalOnProperty.
:::
