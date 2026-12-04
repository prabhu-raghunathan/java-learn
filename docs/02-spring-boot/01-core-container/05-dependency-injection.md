---
title: "Dependency Injection"
sidebar_position: 5
---

:::tip[TL;DR (30-Second Interview Pitch)]
**Dependency Injection (DI)** means a class receives the objects it needs from outside instead of creating them with `new`. It removes the dependency on concrete implementations and so satisfies the **Dependency Inversion Principle** of SOLID. Spring injects by **type** with `@Autowired`, in three styles: **field**, **setter** and **constructor**. **Constructor injection is the recommended one**: dependencies are mandatory and complete at construction, fields can be `final`, errors surface at startup, and tests need no reflection. When several beans match a type, you choose with **`@Primary`** (a default) or **`@Qualifier`** (an explicit name); circular dependencies are best fixed by redesign, or broken with `@Lazy`.
:::

<PriorityKey />

:::info[Where this page sits]
**Before:** [Bean and Its Lifecycle](./04-bean-and-lifecycle.md), which introduced beans and `@Autowired` in passing.
**This page:** Dependency Injection (Concept && Coding lecture 6, typed slides plus both handwritten parts): why DI exists, the three injection styles, circular and ambiguous dependencies.
**Next:** [Bean Scopes](./06-bean-scopes.md).
:::

## 🧭 Start Here

The first page introduced Inversion of Control in one sentence: the container, not your code, creates objects. This page makes that concrete. Almost every class in a real application *uses* other classes (a controller uses a service, a service uses a repository), and the central design question is **how a class gets hold of the objects it uses**. The naive answer, `new`, quietly welds the two classes together. Dependency Injection is the disciplined alternative, and it is the single most heavily examined Spring topic, so the page goes slowly.

The page follows the argument an interviewer expects. First, what goes wrong with `new` (tight coupling and a violated SOLID principle). Second, how DI fixes that and how Spring decides *which* bean to inject. Third, the three ways to inject (field, setter, constructor) with an honest advantage and disadvantage list for each, ending in why constructor injection wins. Finally, the two failures every Spring developer meets sooner or later: **circular dependencies** and **ambiguous dependencies** (two beans of the same type).

The implementation section reproduces each of these behaviours in plain Java, including the exact error wording for ambiguous beans and the working of a lazy proxy, so you can see them rather than just memorise them.

| New concept | One-line meaning |
|---|---|
| **Dependency** | An object another object needs in order to do its work |
| **Tight coupling** | A class creates (`new`) its collaborators, so it is welded to a concrete class |
| **Dependency Inversion Principle (DIP)** | SOLID rule: depend on abstractions (interfaces), not concrete implementations |
| **Dependency Injection (DI)** | Supplying a class's dependencies from outside, the mechanism Spring uses to apply IoC |
| **`@Autowired`** | Ask Spring to inject a bean of the required type |
| **Field / setter / constructor injection** | The three places Spring can put a dependency: directly into a field, via a setter, or via the constructor |
| **Circular dependency** | A needs B and B needs A, so neither can be built first |
| **Ambiguous dependency** | More than one bean matches the requested type |
| **`@Primary`** | Marks the default bean when several match |
| **`@Qualifier`** | Names exactly which bean to inject |
| **`@Lazy` injection point** | Injects a proxy that resolves the real bean on first use |

:::analogy[Wiring a lamp]
A lamp with its power cable permanently soldered to one wall is *tightly coupled*: move house and the lamp is useless. A lamp with a plug can be connected to any socket, including a battery pack in a test. DI is the plug and socket: the class declares the shape of what it needs (the plug), and the container decides what to connect it to.
:::

## 🔴 1. The Problem: Tight Coupling and the Dependency Inversion Principle

Start with the code DI is meant to fix. A `User` class needs an `Order` and creates it itself:

```java
public class User {
    Order order = new Order();
    public User() { System.out.println("initializing user"); }
}
public class Order {
    public Order() { System.out.println("initializing Order"); }
}
```

This looks harmless and has two real problems.

**Problem 1: the classes are tightly coupled.** `User` decides *which* `Order` it gets and *how* it is built. Suppose the creation logic changes: in the future `Order` becomes an interface with several concrete classes (`OnlineOrder`, `OfflineOrder`). Now every place that wrote `new Order()` must change, and `User` has to be edited to say `new OnlineOrder()`. A change in the *dependency* forces a change in its *user*, which is exactly the ripple effect good design tries to avoid. The same coupling makes unit testing hard, because there is no way to give `User` a fake `Order`.

**Problem 2: it breaks the Dependency Inversion Principle.** DIP is the "D" of the SOLID principles and says that high-level code should **not depend on concrete implementations; it should depend on abstractions**. `Order order = new OnlineOrder()` ties `User` to the concrete `OnlineOrder`. The corrected shape declares the field as the abstraction and receives the object from outside:

```java
public class User {
    Order order;                          // an abstraction (interface)
    public User(Order orderObj) {         // supplied from outside
        this.order = orderObj;
    }
}
```

Three terms are often confused, and interviewers like to check them. **DIP** is a design *principle* (depend on abstractions). **IoC** is the *pattern* of handing control of object creation to a framework. **DI** is the *technique* that implements IoC and makes DIP achievable: the dependency is injected from an external source. Spring Boot's answer to "how do I follow DIP?" is therefore dependency injection.

| | Dependency Inversion Principle | Inversion of Control | Dependency Injection |
|---|---|---|---|
| Kind | Design principle (the D in SOLID) | Design pattern | Technique / mechanism |
| Says | Depend on abstractions, not concretions | The framework controls creation and flow | Supply dependencies from outside |
| In Spring | Program to interfaces | The `ApplicationContext` | `@Autowired`, constructor parameters |

:::tip[🎯 Interview angle]
**"What is the problem with creating dependencies using new?"** It tightly couples the class to a concrete implementation: if the dependency changes (say it becomes an interface with several implementations) the using class must change too, and it cannot be tested with a fake. It also violates the Dependency Inversion Principle, which says to depend on abstractions. Injecting the dependency from outside fixes both.
:::

## 🔴 2. What Dependency Injection Is, and How Spring Picks the Bean

Using DI, a class becomes **independent of its dependencies**: it only declares what it needs, and the dependency is injected from an external source. In Spring both classes are simply beans, and one annotation expresses the need:

```java
@Component
public class User {
    @Autowired
    Order order;
}

@Component
public class Order { }
```

`User` and `Order` are now *loosely coupled*. Neither calls `new`; the container builds both and connects them. The lifecycle chapter on the previous page showed where this fits: construct the bean, then inject its dependencies, then `@PostConstruct`.

How does Spring decide what to inject? **`@Autowired` first looks for a bean of the required type, and if exactly one is found, Spring injects it.** The resolution has a clear order that you should be able to recite, because it explains every failure on this page:

| Step | Rule |
|---|---|
| 1 | Find all beans whose **type** is assignable to the requested type |
| 2 | If an `@Qualifier` is present, keep only the bean it names |
| 3 | If several remain, prefer the one marked **`@Primary`** |
| 4 | If several still remain, fall back to matching the **field or parameter name** against the bean name |
| 5 | If exactly one remains, inject it; if none, fail with *no qualifying bean*; if more than one, fail with *expected single matching bean but found N* |

Because the match is by type, injecting an **interface** works with any implementation, which is the entire point of DIP. If exactly one implementation exists, no extra annotation is needed; the moment a second one appears you need `@Primary` or `@Qualifier` (chapter 7).

<RuleCard name="Injection resolves by type, then narrows" tag="@Autowired" why="Knowing the order explains every wiring error you will meet." remember="Type, qualifier, primary, name">

Type match first, then `@Qualifier`, then `@Primary`, then the field/parameter name. Zero candidates fails with "no qualifying bean"; several that cannot be narrowed fail with "expected single matching bean but found N".

</RuleCard>

:::tip[🎯 Interview angle]
**"How does @Autowired decide which bean to inject?"** By type. Spring finds the beans assignable to the required type, narrows with `@Qualifier` if present, then `@Primary`, then the field or parameter name, and injects when exactly one remains. No match fails at startup with "no qualifying bean"; too many gives "expected single matching bean".
:::

## 🔴 3. Field Injection

With **field injection** the dependency is set directly into the field of the class. Spring does it with **reflection**: it iterates over the fields of the bean, finds the ones marked `@Autowired`, resolves each dependency and writes it in.

```java
@Component
public class User {
    @Autowired
    Order order;

    public User() { System.out.println("User initialized"); }
}
```

Its single advantage is that it is **very simple and easy to use**: one annotation, no constructor, no setter. That convenience is why it is common in tutorials, and why interviewers ask about its disadvantages, which are real.

**Disadvantage 1: it cannot be used with immutable fields.** A `final` field must be assigned at construction. Writing `@Autowired public final Order order;` does not compile ("variable might not have been initialized"), because Spring injects *after* the constructor has finished. Field injection therefore forces mutable, non-final dependencies.

**Disadvantage 2: it invites `NullPointerException`.** The class can be instantiated by anyone with `new User()`, in which case nothing injects the field and it stays `null`. Calling `userObj.process()` then throws a `NullPointerException` at `order.process()`. The object is *half-built*, and nothing in its type says so. (The same reason, on the previous page, makes it unsafe to read an injected field inside the constructor.)

**Disadvantage 3: unit testing is awkward.** In a test you want to hand `User` a mock `Order`. With a private injected field and no constructor or setter, the test has no normal way to do it. You must use **reflection**, which is exactly what Mockito's `@Mock` plus `@InjectMocks` do internally: the test class declares `@Mock private Order orderMockObj;` and `@InjectMocks private User user;`, and `MockitoAnnotations.initMocks(this)` (in current Mockito `openMocks`) reflects the mock into the field. Without that machinery, `new User()` leaves the field null.

:::tip[🎯 Interview angle]
**"What are the drawbacks of field injection?"** It cannot be combined with `final`, so dependencies are mutable; the object can be created with `new` and left with null dependencies, risking a `NullPointerException`; and tests need reflection (`@InjectMocks`) to set mocks. Its only advantage is brevity.
:::

## 🔴 4. Setter Injection

With **setter injection** the dependency is set through a setter method, which you annotate with `@Autowired`:

```java
@Component
public class User {
    public Order order;

    public User() { System.out.println("User initialized"); }

    @Autowired
    public void setOrderDependency(Order order) {
        this.order = order;
    }
}
```

Spring constructs the bean with its default constructor and then calls the setter with the matching bean. Two **advantages** follow. The dependency **can be changed any time after the object is created**, because the field is not final. And **testing is easy**, since a test can simply call the setter and pass a mock, no reflection required.

The **disadvantage** is the mirror of that flexibility: **the field cannot be marked `final`**, so the object cannot be immutable, and a `final` field combined with a setter fails to compile (the notes show this error). It also reads poorly, because "as per standard, an object should be initialised during object creation", and with setter injection a freshly constructed object is not yet usable, which hurts readability and maintainability. For that reason the Spring team's guidance is: **constructor injection for mandatory dependencies, setter injection for optional ones** that have sensible defaults or may be reconfigured.

:::tip[🎯 Interview angle]
**"When would you use setter injection?"** For optional dependencies or ones that may be replaced after construction. It is easy to test (call the setter with a mock) but the field cannot be final, so the object is mutable and may exist in a partially configured state. For mandatory dependencies, use the constructor.
:::

## 🔴 5. Constructor Injection (the Recommended Style)

With **constructor injection** the dependency is resolved **at the time the object itself is created**: it arrives as a constructor parameter.

```java
@Component
public class User {
    private final Order order;

    @Autowired
    public User(Order order) {
        this.order = order;
        System.out.println("User initialized");
    }
}
```

Two rules about the annotation are worth knowing exactly. **When a class has only one constructor, `@Autowired` is not mandatory** (from Spring 4.3): Spring uses that constructor automatically, so the annotation can be dropped. **When a class has more than one constructor, `@Autowired` on the one you want Spring to use is mandatory.** If you declare two constructors (`User(Order)` and `User(Invoice)`) and annotate neither, Spring does not know which to call and falls back to looking for a no-argument constructor, failing with a `BeanInstantiationException` whose message ends *"No default constructor found"*, as in your notes. Put `@Autowired` on exactly one of them.

Why is it the recommended style? The notes give four advantages, and each deserves a sentence of explanation:

1. **All mandatory dependencies exist when the object is created.** The object is **100% initialised**, so there is no window in which a field is null: it avoids `NullPointerException` at run time, and unnecessary null checks disappear from the code.
2. **Immutable objects are possible.** The field can be `final`, which is both thread-safe to publish and a clear signal that the dependency never changes. (Field injection cannot do this.)
3. **It fails fast.** If a dependency is missing, the application fails **at startup**, while the context is being built, with a message such as *Parameter 0 of constructor in `User` required a bean of type `Order` that could not be found*. The notes say "during compilation itself"; to be precise, the Spring wiring check happens at context startup (before any request is served), while the *compiler* catches the problem only in code that calls the constructor, such as a test writing `new User()` without an argument. With field injection a missing optional-looking dependency could instead surface later as a null.
4. **Unit testing is easy.** A test just writes `new User(orderMockObj)`: no reflection, no framework, no `@InjectMocks`.

There is a bonus: constructor injection makes a **bloated class visible**. If a constructor needs eight parameters, the class has too many responsibilities, a smell that field injection hides behind a tidy list of annotated fields. In practice many teams pair it with Lombok's `@RequiredArgsConstructor` to avoid writing the constructor by hand.

| | Field | Setter | Constructor |
|---|---|---|---|
| Where injected | Directly into the field (reflection) | Through a setter method | Through a constructor parameter |
| `final` field possible | No | No | **Yes** |
| Object ever half-built | Yes | Yes | **No** |
| Missing dependency noticed | At startup (or as a null later) | At startup (or as a null later) | **At startup, always** |
| Test without a framework | No, needs reflection | Yes, call the setter | **Yes, `new User(mock)`** |
| Fits | Quick demos | Optional dependencies | **Mandatory dependencies (default choice)** |
| Hides too many dependencies | Yes | Somewhat | No, the constructor grows visibly |

:::analogy[Hiring versus equipping later]
Constructor injection is hiring a cashier who arrives with their till and scanner: ready on day one. Setter injection is hiring them and handing the till over later, and field injection is a locker that someone is supposed to fill in secret. Until the locker is filled the cashier cannot work, and the shop cannot tell from outside whether it has been.
:::

:::tip[🎯 Interview angle]
**"Which injection type is best and why?"** Constructor injection. Mandatory dependencies are present when the object is created, so it is never half-built; fields can be `final` (immutable); a missing bean fails fast at startup; and tests simply call the constructor with mocks. Use setter injection for optional dependencies and avoid field injection in production code.
:::

## 🔴 6. Circular Dependency

A **circular dependency** is a cycle in the dependency graph: `Order` needs an `Invoice` and `Invoice` needs an `Order`.

```java
@Component
public class Order {
    @Autowired Invoice invoice;
    public Order() { System.out.println("order initialized"); }
}

@Component
public class Invoice {
    @Autowired Order order;
    public Invoice() { System.out.println("invoice initialized"); }
}
```

To build `Order` Spring needs an `Invoice`; to build that it needs an `Order`; and neither can be finished first. Since **Spring Boot 2.6, circular references are prohibited by default**, so the application fails to start with *APPLICATION FAILED TO START: the dependencies of some of the beans in the application context form a cycle* and a small diagram of `order` and `invoice` pointing at each other. (Before 2.6 Spring tolerated cycles among singleton beans injected by field or setter by exposing a half-built "early reference", which made cycles easy to introduce and hard to see. Constructor-injection cycles could never be resolved and have always failed.)

There are three fixes, in order of preference.

**Solution 1: refactor, and remove the cycle.** A cycle almost always means a missing abstraction. The code that *both* classes depend on can be taken out into a separate class, so that `Order` and `Invoice` each depend on the new class and no longer on each other. This is the only fix that removes the underlying design smell.

**Solution 2: `@Lazy` on the `@Autowired` injection point.** Instead of creating the real bean immediately during startup, Spring injects a **lazy-resolution proxy**, and the real bean is looked up only when the proxy is first used. In the notes the cycle is broken by marking one side:

```java
@Component
public class Invoice {
    @Lazy
    @Autowired
    public Order order;
    public Invoice() { System.out.println("Invoice initialized"); }
}
```

Now `Order` can be created with `Invoice` already available, and `Invoice` holds a proxy for `Order`, so the startup order is no longer a problem. (A `@Lazy` annotation on the *class* is different: it only delays that bean's creation; the cycle is still present if both sides are real references. The notes' two experiments show exactly this: class-level `@Lazy` on `Order` does not help, `@Lazy` on the injection point does.) The demo below reproduces the proxy with `java.lang.reflect.Proxy`.

**Solution 3: `@PostConstruct` with a setter.** `Invoice` gets a `setOrder` method and no injected field; `Order` injects `Invoice` and, in its `@PostConstruct` method, calls `invoice.setOrder(this)`. The cycle is closed by hand, after both objects exist. It works but is a workaround for a design problem, and it makes the wiring invisible to readers.

| Fix | How | When | Cost |
|---|---|---|---|
| Refactor | Extract the shared logic into a third class | Always try first | Some design work, but the cycle is truly gone |
| `@Lazy` on the injection point | Inject a proxy, resolve on first use | When refactoring is not possible quickly | A proxy, and hidden resolution at first call |
| `@PostConstruct` + setter | Close the cycle manually after construction | Rarely | Hidden wiring, mutable field |

:::tip[🎯 Interview angle]
**"What is a circular dependency and how do you resolve it?"** Two or more beans that depend on each other, so none can be created first. Spring Boot 2.6+ fails startup on it by default. The right fix is to refactor and extract the shared logic into a third class; otherwise use `@Lazy` on one injection point so a proxy is injected and the real bean is resolved on first use, or set the reference in a `@PostConstruct` method. Constructor-injection cycles can only be fixed by redesign or `@Lazy`.
:::

## 🔴 7. Ambiguous Dependencies: `@Primary` and `@Qualifier`

Because injection is by type, trouble starts when **more than one bean has the requested type**. Say `Order` is an interface with two implementations, both `@Component`:

```java
public interface Order { }
@Component public class OnlineOrder  implements Order { ... }
@Component public class OfflineOrder implements Order { ... }

@Component
public class User {
    @Autowired
    Order order;          // which one?
}
```

Spring cannot choose and the application fails with *APPLICATION FAILED TO START* and `UnsatisfiedDependencyException: Error creating bean with name 'user'`. Look at the root of the exception chain and you find `NoUniqueBeanDefinitionException: ... expected single matching bean but found 2: offlineOrder,onlineOrder`. (`UnsatisfiedDependencyException` is the wrapper Spring uses for *any* injection failure, so always read down to the "Caused by".) The notes call this the **unsatisfied dependency** problem. There are two solutions.

**Solution 1: `@Primary`.** Mark one implementation as the default choice. When several beans match and Spring cannot otherwise tell, it picks the `@Primary` one automatically:

```java
@Primary
@Component
public class OnlineOrder implements Order { ... }
```

Now `User` receives `OnlineOrder` (the notes' log shows `Online order initialized`, then `User initialized`). `@Primary` is the right tool for "this is the normal one, the others are exceptions", and it keeps the injection points free of names.

**Solution 2: `@Qualifier`.** Tell Spring *exactly* which bean to use by name or custom label. Give each bean a qualifier and name the one you want at the injection point:

```java
@Component @Qualifier("onlineOrderName")  public class OnlineOrder  implements Order { ... }
@Component @Qualifier("offlineOrderName") public class OfflineOrder implements Order { ... }

@Component
public class User {
    @Qualifier("offlineOrderName")
    @Autowired
    Order order;
}
```

This injects `OfflineOrder` (the log shows `Offline order initialized` before `User initialized`). `@Qualifier` is the right tool when different consumers need *different* implementations.

If both are present, **`@Qualifier` wins over `@Primary`**: a qualifier is an explicit request, `@Primary` only a default. A third, implicit route also exists: if you name the field or constructor parameter the same as a bean (`Order onlineOrder`) and nothing else narrows the choice, Spring uses the name as a last-resort qualifier. It works, but renaming a variable silently changes behaviour, so prefer an explicit annotation.

| | `@Primary` | `@Qualifier` |
|---|---|---|
| Put on | The bean class (or `@Bean` method) | The injection point (and optionally the bean) |
| Meaning | "Use me when nothing else is specified" | "Use exactly this one" |
| Number of beans it can mark | One per type | Any |
| Precedence | Lower | Higher (wins over `@Primary`) |
| Good for | One obvious default | Several consumers needing different beans |

:::tip[🎯 Interview angle]
**"Two beans implement the same interface and the app fails to start. What do you do?"** The failure is `UnsatisfiedDependencyException` caused by `NoUniqueBeanDefinitionException`. Mark the default with `@Primary`, or select explicitly with `@Qualifier("beanName")` at the injection point; `@Qualifier` takes precedence. If the choice should depend on configuration, define a single `@Bean` that picks the implementation (next section of the notes, Dynamic Bean Initialization).
:::

## ⚙️ Going Deeper (How Injection Works)

### 🔴 Who performs the injection

`@Autowired` is not magic in the language; it is handled by a `BeanPostProcessor` named **`AutowiredAnnotationBeanPostProcessor`**. For each bean it inspects the class for `@Autowired` constructors, fields and methods, resolves each requirement through the bean factory (the type-then-qualifier-then-primary-then-name procedure above) and injects the result using reflection. Constructor injection happens when the bean is *instantiated*; field and setter injection happen in the *populate properties* step right after, which is why a constructor cannot see field-injected values.

### 🟠 `@Autowired` versus `@Resource` versus `@Inject`

| | `@Autowired` (Spring) | `@Resource` (Jakarta / JSR-250) | `@Inject` (Jakarta / JSR-330) |
|---|---|---|---|
| Resolves | By **type** first | By **name** first, then by type | By **type** first |
| Optional | `required = false` | No | Needs `Optional` / `Provider` |
| Narrowing | `@Qualifier`, `@Primary` | The `name` attribute | `@Named` |
| Works on | Constructor, field, setter, parameters | Field, setter | Constructor, field, setter |

### 🟠 Optional, multiple and deferred injection

An optional dependency can be injected as `@Autowired(required = false)`, an `Optional<Order>`, or `@Nullable`. If you declare `List<Order>` (or `Map<String, Order>`), Spring injects **all** matching beans, a handy way to implement the strategy pattern without any `if`. And **`ObjectProvider<Order>`** (or `Provider`) injects a *handle* instead of the bean, so you call `getObject()` when you need it: the right tool for a prototype bean inside a singleton (next page) or an optional bean you want to look up lazily.

### 🟠 How cycles used to "work"

Before Boot 2.6, Spring resolved singleton cycles using three internal caches (the "three-level cache"): it instantiated bean A, stored an **early reference** to the half-built A in a cache, and injected that reference into B. That is why field-injection cycles worked and constructor-injection cycles did not (a constructor cannot receive an object that does not exist yet). Boot 2.6 switched `spring.main.allow-circular-references` to `false` to stop teams relying on it; setting it back to `true` is a temporary escape hatch, not a fix.

### 🟡 What `@InjectMocks` really does

Mockito tries, in order, **constructor injection** (the biggest constructor it can fill with mocks), then **property/setter injection**, then **field injection**, matching mocks to targets by type and then by name. This is why a class designed for constructor injection works in tests with no special support, while a field-injected class depends on Mockito's reflection fallback.

:::danger[Interview Trap: "@Autowired makes the bean non-null"]
`@Autowired` only works on objects **Spring created**. `new User()` in your own code leaves every `@Autowired` field `null`. Likewise, "fail fast at compile time" is not what Spring does: wiring failures appear at **startup**, which is still before any request, but not at `javac` time.
:::

## 💻 Java Implementation

:::tip[Run it yourself]
Blocks 1 to 3 are plain Java, compiled and run on JDK 21 with outputs copied from the run. The program is a tiny by-type resolver with `@Primary`, `@Qualifier` and the name fallback, plus the circular-dependency and testing scenarios. Blocks 4 to 9 are Spring Boot code from your notes; they need Spring on the classpath, which the environment used to write this page could not download, so run them in your project and compare with the log lines in the comments.
:::

### 1. The resolver: `@Primary`, `@Qualifier` and the name fallback

```java title="DiDemo.java (part 1: choosing among several beans)" showLineNumbers
interface Order { String create(); }
@Component("onlineOrder")  static class OnlineOrder  implements Order { public String create() { return "created online order"; } }
@Component("offlineOrder") static class OfflineOrder implements Order { public String create() { return "created offline order"; } }
@Primary @Component("primaryOnline") static class PrimaryOnlineOrder implements Order { public String create() { return "created online order (primary)"; } }

static class ByTypeUser { @Autowired Order order; }                                   // field name matches no bean
static class QualUser   { @Qualifier("offlineOrder") @Autowired Order order; }        // explicit choice
static class NameUser   { @Autowired Order onlineOrder; }                             // field name = bean name

// resolve(): 1 collect beans by type, 2 apply @Qualifier, 3 prefer @Primary, 4 fall back to the field name,
//            5 zero => "No qualifying bean", still many => "expected single matching bean but found N"

public static void main(String[] args) throws Exception {
    List<Class<?>> two = List.of(OnlineOrder.class, OfflineOrder.class);
    System.out.println("1 two candidates, no hint  : " + wire(two, new ByTypeUser()));
    System.out.println("2 @Primary on one          : " + wire(List.of(PrimaryOnlineOrder.class, OfflineOrder.class), new ByTypeUser()));
    System.out.println("3 @Qualifier(offlineOrder) : " + wire(two, new QualUser()));
    System.out.println("4 field name = bean name   : " + wire(two, new NameUser()));
    // 1 two candidates, no hint  : expected single matching bean but found 2: onlineOrder,offlineOrder
    // 2 @Primary on one          : created online order (primary)
    // 3 @Qualifier(offlineOrder) : created offline order
    // 4 field name = bean name   : created online order
}
```

### 2. Circular dependencies: the failure and the `@Lazy` fix

```java title="DiDemo.java (part 2: cycles)" showLineNumbers
// A needs B and B needs A through their CONSTRUCTORS; Ctx tracks which beans are "currently in creation"
Ctx c1 = new Ctx();
c1.defs.put("a", () -> new A((Svc) c1.get("b")));
c1.defs.put("b", () -> new B((Svc) c1.get("a")));
try { c1.get("a"); } catch (IllegalStateException e) { System.out.println("5 constructor cycle         : " + e.getMessage()); }
// 5 constructor cycle         : BeanCurrentlyInCreationException: a (cycle: [a, b])

// @Lazy on the injection point: B receives a PROXY for A that resolves the real A on first use
Ctx c2 = new Ctx();
c2.defs.put("a", () -> new A((Svc) c2.get("b")));
// highlight-next-line
c2.defs.put("b", () -> new B(c2.lazy("a")));          // lazy(): java.lang.reflect.Proxy -> get("a") on each call
c2.get("a");
System.out.println("6 @Lazy proxy breaks cycle  : " + ((Svc) c2.get("b")).name());
// 6 @Lazy proxy breaks cycle  : B->A
```

### 3. Why constructor injection tests better

```java title="DiDemo.java (part 3: testing)" showLineNumbers
static class FieldUser { @Autowired Order order; String run() { return order.create(); } }
static class CtorUser  { private final Order order; CtorUser(Order order) { this.order = order; } String run() { return order.create(); } }

FieldUser fu = new FieldUser();
try { fu.run(); } catch (NullPointerException e) { System.out.println("8 new FieldUser().run()     : NullPointerException"); }
Order stub = () -> "stub order";
Field f = FieldUser.class.getDeclaredField("order"); f.setAccessible(true); f.set(fu, stub);   // reflection, like @InjectMocks
System.out.println("9 field injection in test   : " + fu.run() + "   (needed reflection)");
// highlight-next-line
System.out.println("10 constructor injection    : " + new CtorUser(stub).run() + "   (plain new)");
// 8 new FieldUser().run()     : NullPointerException
// 9 field injection in test   : stub order   (needed reflection)
// 10 constructor injection    : stub order   (plain new)
```

### 4. The three injection styles in Spring

```java title="Field injection" showLineNumbers
@Component
public class User {
    @Autowired
    Order order;                                    // set by reflection after construction

    public User() { System.out.println("User initialized"); }
}
```

```java title="Setter injection" showLineNumbers
@Component
public class User {
    public Order order;                             // cannot be final

    public User() { System.out.println("User initialized"); }

    @Autowired
    public void setOrderDependency(Order order) {
        this.order = order;
    }
}
```

```java title="Constructor injection (recommended)" showLineNumbers
@Component
public class User {
    // success-next-line
    private final Order order;                      // ✅ final is possible

    // @Autowired is optional here: a single constructor is used automatically (Spring 4.3+)
    public User(Order order) {
        this.order = order;
        System.out.println("User initialized");
    }
}
```

### 5. Final fields and field/setter injection do not mix

```java title="❌ final with field injection does not compile" showLineNumbers
@Component
public class User {
    @Autowired
    // error-next-line
    public final Order order;              // ❌ variable 'order' might not have been initialized

    public User() { System.out.println("User initialized"); }
}
```

### 6. More than one constructor needs `@Autowired`

```java title="❌ two constructors, no @Autowired" showLineNumbers
@Component
public class User {
    Order order;
    Invoice invoice;

    public User(Order order)     { this.order = order;     System.out.println("User initialized with only Order"); }
    public User(Invoice invoice) { this.invoice = invoice; System.out.println("User initialized with only Invoice"); }
}
// BeanInstantiationException: Failed to instantiate [...User]: No default constructor found
```

```java title="✅ mark the one Spring should use" showLineNumbers
@Component
public class User {
    Order order;
    Invoice invoice;

    public User(Order order)     { this.order = order;     System.out.println("User initialized with only Order"); }

    // success-next-line
    @Autowired                                       // ✅ exactly one annotated constructor
    public User(Invoice invoice) { this.invoice = invoice; System.out.println("User initialized with only Invoice"); }
}
// startup log: Invoice initialized, then User initialized with only Invoice
```

### 7. Breaking a cycle with `@Lazy` on the injection point

```java title="Order.java and Invoice.java" showLineNumbers
@Component
public class Order {
    @Autowired
    Invoice invoice;
    public Order() { System.out.println("order initialized"); }
}

@Component
public class Invoice {
    // highlight-next-line
    @Lazy                                           // inject a proxy, resolve Order on first use
    @Autowired
    public Order order;
    public Invoice() { System.out.println("Invoice initialized"); }
}
// startup succeeds: Invoice initialized, then order initialized (instead of "dependencies form a cycle")
```

### 8. Breaking a cycle with `@PostConstruct` and a setter

```java title="Order.java and Invoice.java (post-construct fix)" showLineNumbers
@Component
public class Order {
    @Autowired
    Invoice invoice;

    public Order() { System.out.println("Order initialized"); }

    @PostConstruct
    public void initialize() {
        invoice.setOrder(this);                     // close the cycle by hand after construction
    }
}

@Component
public class Invoice {
    Order order;                                    // not injected by Spring

    public Invoice() { System.out.println("Invoice initialized"); }

    public void setOrder(Order order) { this.order = order; }
}
```

### 9. `@Primary` and `@Qualifier` on two implementations

```java title="@Primary" showLineNumbers
public interface Order { }

@Primary
@Component
public class OnlineOrder implements Order {
    public OnlineOrder() { System.out.println("Online order initialized"); }
}

@Component
public class OfflineOrder implements Order {
    public OfflineOrder() { System.out.println("Offline order initialized"); }
}

@Component
public class User {
    @Autowired
    Order order;                                    // OnlineOrder is chosen
    public User() { System.out.println("User initialized"); }
}
```

```java title="@Qualifier" showLineNumbers
@Component
@Qualifier("onlineOrderName")
public class OnlineOrder implements Order { ... }

@Component
@Qualifier("offlineOrderName")
public class OfflineOrder implements Order { ... }

@Component
public class User {
    // highlight-next-line
    @Qualifier("offlineOrderName")
    @Autowired
    Order order;                                    // OfflineOrder is chosen
}
```

## 🧪 Predict the Output

<Predict n="1" title="Two implementations, no hint" output="expected single matching bean but found 2: onlineOrder,offlineOrder">

```java
@Component("onlineOrder")  class OnlineOrder  implements Order { }
@Component("offlineOrder") class OfflineOrder implements Order { }
@Component class User { @Autowired Order order; }   // field name 'order' matches no bean
```

Two beans fit the type `Order`, there is no `@Qualifier`, no `@Primary`, and the field name `order` matches neither bean name, so the resolver cannot narrow the choice. Spring fails the startup with `NoUniqueBeanDefinitionException` (wrapped in `UnsatisfiedDependencyException` for bean `user`).

</Predict>

<Predict n="2" title="@Primary on one implementation" output="created online order (primary)">

```java
@Primary @Component("primaryOnline") class PrimaryOnlineOrder implements Order { }
@Component("offlineOrder")           class OfflineOrder       implements Order { }
@Component class User { @Autowired Order order; }
```

Both match the type, but `@Primary` marks the default, so the primary bean is injected and nothing fails. The injection point carries no name at all, which is the point of `@Primary`.

</Predict>

<Predict n="3" title="@Qualifier beats the default" output="created offline order">

```java
@Component class User { @Qualifier("offlineOrder") @Autowired Order order; }
// beans: onlineOrder and offlineOrder
```

`@Qualifier` is an explicit request: it filters the candidates down to the bean named `offlineOrder`, which is injected. Even if `onlineOrder` were `@Primary`, the qualifier would still win.

</Predict>

<Predict n="4" title="Field name as a last-resort qualifier" output="created online order">

```java
@Component class User { @Autowired Order onlineOrder; }   // beans: onlineOrder and offlineOrder, no annotations
```

When type matching leaves several candidates and nothing else narrows them, Spring compares the field name with the bean names. `onlineOrder` equals the bean name `onlineOrder`, so that bean is chosen. Renaming the field would break the app, so prefer an explicit `@Qualifier`.

</Predict>

<Predict n="5" title="A constructor cycle" output="BeanCurrentlyInCreationException: a (cycle: [a, b])">

```java
// A(Svc b) and B(Svc a): each needs the other in its constructor
ctx.get("a");
```

Creating `a` requires `b`, creating `b` requires `a`, which is still in creation, and no half-built reference can be passed to a constructor. Spring raises `BeanCurrentlyInCreationException` listing the cycle. Constructor cycles cannot be resolved by the container, only by redesign or a lazy proxy.

</Predict>

<Predict n="6" title="The lazy proxy breaks the cycle" output="B->A">

```java
// B receives a lazy proxy of A instead of the real A
c2.defs.put("b", () -> new B(c2.lazy("a")));
System.out.println(((Svc) c2.get("b")).name());   // B.name() returns "B->" + a.name()
```

`B` gets a proxy, so creating `b` no longer needs a finished `a`. By the time `name()` is called, the proxy resolves the real `A` and `a.name()` returns `A`. This is what `@Lazy` on the injection point does with a CGLIB or JDK proxy.

</Predict>

<Predict n="7" title="Field injection without Spring" output="NullPointerException, then stub order after reflection">

```java
FieldUser fu = new FieldUser();     // @Autowired Order order;  run() calls order.create()
fu.run();
```

`new FieldUser()` bypasses the container, so the `@Autowired` field is `null` and `run()` throws a `NullPointerException`. A test must set the field through reflection (what `@InjectMocks` does); a constructor-injected class would simply be created with `new CtorUser(stub)`.

</Predict>

## 🪜 Follow-up Ladder

<Ladder title="From new to @Lazy">
<Rung q="What is dependency injection and what problem does it solve?">

Supplying a class's dependencies from outside rather than creating them with `new`. It removes the coupling to concrete classes (so changing or swapping a dependency does not change the user) and satisfies the Dependency Inversion Principle. Testing becomes simple because a mock can be injected.

</Rung>
<Rung q="What are the three injection types, with pros and cons?">

Field: simplest, but no `final`, null risk and reflection-based tests. Setter: changeable and easy to test, but not final and may leave the object half-configured. Constructor: mandatory dependencies, final fields, fail-fast, trivial tests; the recommended default, with setter injection for optional dependencies.

</Rung>
<Rung q="When is @Autowired required on a constructor?">

When the class has more than one constructor. With a single constructor Spring uses it automatically (since 4.3). With several and no `@Autowired`, Spring looks for a no-argument constructor and fails with "No default constructor found".

</Rung>
<Rung q="Two beans of the same type: what happens and how do you fix it?">

Startup fails with `UnsatisfiedDependencyException` caused by `NoUniqueBeanDefinitionException`. Use `@Primary` for a default or `@Qualifier` to name the bean at the injection point; `@Qualifier` takes precedence. For configuration-driven choice, a single `@Bean` method that selects the implementation.

</Rung>
<Rung q="How do circular dependencies arise, why did Boot 2.6 change the default, and how do you fix them?">

Beans that need each other cannot be created first. Before 2.6 Spring hid field/setter cycles using early references; Boot 2.6 forbids them by default (`spring.main.allow-circular-references=false`) because they signal a design problem. Fix by extracting shared logic, or `@Lazy` on an injection point, or a `@PostConstruct` setter; constructor cycles always need redesign or `@Lazy`.

</Rung>
</Ladder>

## 🚑 Production Scenarios

:::incident[Startup fails after adding a second implementation]
**Symptom:** a release adds `OfflineOrder` next to `OnlineOrder`; the service no longer starts in any environment: APPLICATION FAILED TO START, `UnsatisfiedDependencyException` for bean `user`.
**Why:** `Order` is injected by type; with two beans that match, Spring cannot choose. The log's last "Caused by" names `NoUniqueBeanDefinitionException: expected single matching bean but found 2`.
**Fix:** mark the default implementation `@Primary`, or put `@Qualifier("...")` on each injection point that needs a specific one; if the choice depends on environment, expose one `@Bean` selected by a property.
**Prevention:** a `@SpringBootTest` context-load test in CI catches wiring errors before deployment, and prefer injecting small interfaces with one obvious default.
:::

:::incident[A "harmless" refactor creates a startup cycle]
**Symptom:** after a service starts calling another service that already depends on it, the app stops with "the dependencies of some of the beans in the application context form a cycle".
**Why:** `OrderService` and `InvoiceService` now inject each other. Boot 2.6+ no longer tolerates it.
**Fix:** extract the shared behaviour into a third bean both can use (for example `PricingService`); if that is not possible right now, add `@Lazy` on one injection point as a stopgap.
**Prevention:** do not turn on `spring.main.allow-circular-references=true` to make the error disappear, and review dependency direction (controller to service to repository) in code review.
:::

:::incident[NullPointerException only in tests]
**Symptom:** a service works in production but its unit test throws a `NullPointerException` on the first call.
**Why:** the class uses `@Autowired` field injection; the test creates it with `new` and Spring never injects the field.
**Fix:** switch the class to constructor injection and construct it with a mock in the test (or use `@InjectMocks`).
**Prevention:** use constructor injection by default so a class cannot exist without its dependencies.
:::

## 🚨 Interview Gotchas & Edge Cases

:::warning[The Most Common Question]
**"What are the types of dependency injection, and which do you prefer?"** Field, setter and constructor. Prefer constructor injection: dependencies are mandatory and present at creation, fields can be `final`, a missing bean fails at startup, and tests need only `new Service(mock)`. Use setters for optional dependencies, and avoid field injection.
:::

- **DI is the mechanism of IoC; DIP is the principle.** Do not mix the three terms.
- **Injection is by type first.** Interfaces with several implementations need `@Primary` or `@Qualifier`.
- **`@Qualifier` outranks `@Primary`;** the field or parameter name is only a last resort.
- **`UnsatisfiedDependencyException` is a wrapper.** The real cause is the bottom "Caused by" (no bean, or more than one).
- **One constructor needs no `@Autowired`; several need exactly one.**
- **`final` plus field or setter injection does not compile.**
- **`new` bypasses injection.** Fields stay null.
- **Fail fast means at startup, not at compile time.**
- **Circular references are forbidden by default from Boot 2.6,** and constructor cycles never worked.
- **Class-level `@Lazy` does not break a cycle;** `@Lazy` on the injection point (a proxy) does.
- **Constructor with many parameters is a design smell,** not a reason to switch to field injection.

## ⚡ Essential Interview Recall

A one-screen revision list. Every point is explained in the chapters above.

**Why DI**
- 🔴 `new` couples a class to a concrete implementation and breaks the **Dependency Inversion Principle** (depend on abstractions).
- 🔴 DIP = principle, IoC = pattern, DI = technique; DI makes classes independent of their dependencies and easy to test.
- 🔴 `@Autowired` injects by **type**; narrowing order: `@Qualifier`, `@Primary`, field/parameter name.

**Injection styles**
- 🔴 Field: simple, but no `final`, null risk, tests need reflection (`@InjectMocks`).
- 🔴 Setter: changeable and testable, but no `final`, may be half-configured; for optional dependencies.
- 🔴 Constructor (**recommended**): complete object, `final`, fail fast at startup, `new X(mock)` in tests.
- 🟠 Single constructor: `@Autowired` optional (4.3+); several constructors: put `@Autowired` on exactly one, otherwise "No default constructor found".

**Problems**
- 🔴 Circular dependency: forbidden by default since Boot 2.6; fix by refactoring, `@Lazy` on the injection point, or `@PostConstruct` + setter.
- 🔴 Ambiguous beans: `UnsatisfiedDependencyException` caused by `NoUniqueBeanDefinitionException`; fix with `@Primary` (default) or `@Qualifier` (explicit, wins).
- 🟠 `List<T>` / `Map<String,T>` inject all beans; `ObjectProvider<T>` defers lookup.
- 🟡 `AutowiredAnnotationBeanPostProcessor` does the work; `@Autowired` (type) vs `@Resource` (name) vs `@Inject` (JSR-330).

:::speak[Which dependency injection style do you use and why?]
I use constructor injection for mandatory dependencies. Dependency injection means a class receives what it needs from outside instead of calling new, which removes the coupling to concrete classes and satisfies the Dependency Inversion Principle. Spring injects by type, so with one implementation it just works. Spring offers field, setter and constructor injection. Field injection is short but the field cannot be final, an object created with new has null dependencies, and tests need reflection. Setter injection allows changing the dependency but also leaves a mutable, possibly half-configured object, so I keep it for optional dependencies. Constructor injection gives me a fully initialised object with final fields, a missing bean fails at startup, and in a unit test I simply pass a mock into the constructor. With a single constructor I don't even need the annotation. When two beans match a type, I fix it with at Primary for a default or at Qualifier for an explicit choice, and I treat circular dependencies as a design problem to refactor, using at Lazy only as a stopgap.
:::
