---
title: "AOP: Basics and Pointcuts"
sidebar_position: 7
---

:::tip[TL;DR (30-Second Interview Pitch)]
**Aspect-Oriented Programming (AOP)** lets you run code **before, after or around** method calls without touching those methods, so cross-cutting concerns such as logging, transactions and security live in one reusable module called an **aspect**. A **pointcut** is the expression that says *which* methods are intercepted (`execution`, `within`, `@annotation`, `args`, `target`, combined with `&&` and `||`); an **advice** is the code that runs there. Spring implements it with proxies, so only calls that go through a Spring bean are intercepted.
:::

<PriorityKey />

:::info[Where this page sits]
**Before:** [Profiles](../02-configuration/03-profiles.md).
**This page:** AOP, the concepts and the pointcut designators (Concept && Coding lecture 11, Part 1: typed slides and handwritten notes).
**Next:** [AOP: Advice and Internals](./08-aop-advice-and-internals.md), covering the advice types, join points, and how Spring builds the proxy.
:::

## 🧭 Start Here

Every application has code that is not business logic but must appear in many places: log the entry to a method, check that the caller is allowed, open and commit a transaction, record how long something took. Written by hand it is **boilerplate and repetition**: the same few lines pasted into dozens of methods, hard to change and easy to forget. Such concerns are called **cross-cutting** because they cut across the normal layers of controller, service and repository.

AOP's answer is to take that repeated code out of the methods and put it in one place, an **aspect**, together with a rule saying where it applies. The business methods then contain only business logic, and the aspect "intercepts the method invocation" to perform some task before and after it. The lecture lists the typical uses (logging, transaction management, security) and the benefits: reusability and maintainability.

This first page covers the **vocabulary** and the **pointcut language**, which is the part you must be able to read and write in an interview: what each designator matches, how the wildcards `*` and `..` behave, and how to combine and name pointcuts. The second page covers the advice types and the internals (what a join point is and how the proxy is built at startup).

You need one dependency to use it:

```xml title="pom.xml"
<dependency>
    <groupId>org.springframework.boot</groupId>
    <artifactId>spring-boot-starter-aop</artifactId>
</dependency>
```

| New concept | One-line meaning |
|---|---|
| **Cross-cutting concern** | Behaviour needed in many unrelated places (logging, security, transactions) |
| **Aspect** | A module (a class annotated `@Aspect`) that holds cross-cutting code |
| **Advice** | The action taken (`@Before`, `@After`, `@Around`, ...) plus the method that performs it |
| **Pointcut** | An expression saying *where* the advice applies |
| **Join point** | A point in execution where advice could apply: here, a method invocation |
| **Target** | The original object whose method is being intercepted |
| **Proxy** | The generated stand-in Spring injects, which runs the advice around the target |
| **Designator** | The keyword at the start of a pointcut (`execution`, `within`, `args`, ...) |

:::analogy[A security desk at a building entrance]
Every office inside does its own work (business logic). Rather than putting a guard inside every office, the building has one desk at the entrance that checks badges and logs visitors. The desk is the aspect, the rule "everyone entering floors 2 to 9" is the pointcut, and the checking and logging is the advice. The offices never know the desk exists.
:::

## 🔴 1. What AOP Solves: Cross-Cutting Concerns

Suppose three controller methods must each log when they are called. Without AOP you add a `System.out.println` or a logger call at the top of each, and then you need to log the exit as well, then the duration, then the arguments. Soon every method is half bookkeeping. Changing the log format means editing every method, and a new method silently lacks logging until someone remembers.

With AOP the logging is written **once**, in an aspect, and the aspect is told which methods to wrap. The methods stay as they were. This is the real value in an interview answer: AOP separates **what the method does** from **what must happen around it**, improving reusability (one implementation applied in many places) and maintainability (one place to change).

It is important to know where Spring itself uses it, because it makes the topic concrete: **`@Transactional`** (the transaction begins before your method and commits or rolls back after it), **`@Cacheable`**, **`@Async`**, **method security** such as `@PreAuthorize`, and `@Retryable` are all implemented as aspects. Understanding AOP is understanding why these annotations work, and why they sometimes do not (the self-invocation trap on the next page).

:::tip[🎯 Interview angle]
**"What is AOP and why use it?"** Aspect-Oriented Programming moves cross-cutting concerns such as logging, transactions and security out of business code into reusable aspects that run before, after or around chosen methods. It removes boilerplate and repetition and makes the concerns reusable and maintainable. Spring's `@Transactional` is itself an aspect.
:::

## 🔴 2. Your First Aspect

The lecture's demo has an ordinary controller with one endpoint and a separate aspect:

```java title="Employee.java" showLineNumbers
@RestController
@RequestMapping(value = "/api/")
public class Employee {

    @GetMapping(path = "/fetchEmployee")
    public String fetchEmployee() {
        return "item fetched";
    }
}
```

```java title="LoggingAspect.java" showLineNumbers
@Component
@Aspect
public class LoggingAspect {

    // highlight-next-line
    @Before("execution(public String com.conceptandcoding.learningspringboot.Employee.fetchEmployee())")
    public void beforeMethod() {
        System.out.println("inside beforeMethod Aspect");
    }
}
// GET /api/fetchEmployee prints, in order:
//   inside beforeMethod Aspect
//   item fetched               <- the browser response; the advice ran first
```

The class needs **both** annotations. `@Aspect` marks it as an aspect, but it is `@Component` that makes it a Spring bean; without a bean Spring never sees it (AspectJ's own annotation is not a stereotype). The controller contains no logging code at all.

The slide labels the two halves, and you should name them precisely in an interview. The string inside `@Before(...)` is the **pointcut**: it says *where*. The `@Before` annotation together with the method below it is the **advice**: it says *what* and *when*. Within the pointcut, the notes point out that the **access modifier is optional** (you may omit `public`) but the **return type is mandatory** (you can write `*` for "any", but not leave it out).

```mermaid
flowchart TB
    R["HTTP request GET /api/fetchEmployee"] --> P["Proxy around Employee"]
    P --> A{"Pointcut matches this method?"}
    A -- "yes" --> B["Run @Before advice: beforeMethod()"]
    B --> T["Run the real fetchEmployee()"]
    A -- "no" --> T
    T --> X["Return the response"]
```

:::tip[🎯 Interview angle]
**"What are the parts of an aspect?"** The aspect is the class (`@Aspect` plus `@Component`); the advice is the action (`@Before`, `@After`, `@Around`) and its method; the pointcut is the expression naming where it applies. The target is the intercepted bean, and Spring runs the advice through a proxy.
:::

## 🔴 3. The `execution` Designator and Its Wildcards

A **pointcut expression** begins with a **designator** that decides what kind of thing is matched. The most important is **`execution`**, which "matches a particular method in a particular class". Its shape is:

```text
execution( [access-modifier] return-type  package.Class.method(parameters) )
```

Two wildcards make patterns flexible. **`*`** matches **any single item** (one return type, one class or method name, one parameter). **`..`** matches **zero or more**: in the parameter list it means any number of parameters, and inside a package name it means "this package and all sub-packages". The lecture builds up a ladder of patterns, and the table below is checked against three real signatures (run on JDK 21 with a small matcher): **A** `String Employee.fetchEmployee()`, **B** `String Employee.fetchEmployee(String)` and **C** `void Employee.helper(String)`.

| Pointcut (class shortened to `Employee`) | Meaning | A | B | C |
|---|---|---|---|---|
| `execution(String Employee.fetchEmployee())` | Exact: returns `String`, no parameters | ✅ | ❌ | ❌ |
| `execution(* Employee.fetchEmployee())` | **Any return type**, no parameters | ✅ | ❌ | ❌ |
| `execution(void Employee.fetchEmployee())` | Wrong return type | ❌ | ❌ | ❌ |
| `execution(* Employee.*(String))` | **Any method** with exactly one `String` parameter | ❌ | ✅ | ✅ |
| `execution(String Employee.fetchEmployee(*))` | `fetchEmployee` with **exactly one** parameter of any type | ❌ | ✅ | ❌ |
| `execution(String Employee.fetchEmployee(..))` | `fetchEmployee` with **zero or more** parameters | ✅ | ✅ | ❌ |
| `execution(String com.conceptandcoding..fetchEmployee())` | `fetchEmployee()` in **any class** of the package and its sub-packages | ✅ | ❌ | ❌ |
| `execution(* com.conceptandcoding..*(..))` | **Every method** of every class in the package tree | ✅ | ✅ | ✅ |
| `execution(* com.other..*(..))` | A different package: matches nothing here | ❌ | ❌ | ❌ |

The important subtlety is `(*)` versus `(..)`. `(*)` means "exactly one parameter", so it does **not** match a no-argument method (column A is ❌); `(..)` means "any number, including none". The last row also shows a quiet failure mode: a pointcut that matches nothing produces **no error**, the advice simply never runs.

<RuleCard name="Read an execution pointcut left to right" tag="Pointcut" why="Each part has its own wildcard rules, and mixing them up silently matches the wrong methods." remember="Return, class, method, params; star one, dots many">

`execution(modifier? returnType package.Class.method(params))`. Modifier optional; return type required (`*` for any). `*` is exactly one item; `..` is zero or more (parameters, or sub-packages). `(*)` needs one argument; `(..)` accepts any.

</RuleCard>

:::analogy[Postal addresses with wildcards]
A pointcut is an address filter. `*` is "any house on this street"; `..` is "any street in this district or below". A filter for `(*)` is "parcels with exactly one item"; `(..)` is "parcels of any size, even empty ones".
:::

:::tip[🎯 Interview angle]
**"What is the difference between `(*)` and `(..)` in a pointcut?"** `(*)` matches methods with exactly one parameter of any type, so it excludes no-argument methods; `(..)` matches any number of parameters including none. Likewise `..` in a package name means the package and all its sub-packages.
:::

## 🔴 4. `within` and `@within`: Matching by Class or Package

**`within`** matches **all methods inside a class or package**, regardless of the method's name, return type or parameters. It is shorter than `execution` when you want "everything in this class":

```java
@Before("within(com.conceptandcoding.learningspringboot.Employee)")      // each method in the class Employee
@Before("within(com.conceptandcoding.learningspringboot..*)")            // each method in this package and sub-packages
```

**`@within`** matches any method in a class that **carries a given annotation**. The lecture uses it to advise every `@Service` class: `EmployeeUtil` is annotated `@Service`, and the controller (annotated `@RestController`) is not.

```java title="@within the @Service stereotype" showLineNumbers
@RestController
@RequestMapping(value = "/api/")
public class Employee {
    @Autowired EmployeeUtil employeeUtil;

    @GetMapping(path = "/fetchEmployee")
    public String fetchEmployee() {
        employeeUtil.employeeHelperMethod();
        return "item fetched";
    }
}

@Service
public class EmployeeUtil {
    public void employeeHelperMethod() { System.out.println("employee helper method called"); }
}

@Aspect @Component
public class LoggingAspect {
    // highlight-next-line
    @Before("@within(org.springframework.stereotype.Service)")
    public void beforeMethod() { System.out.println("inside beforeMethod aspect"); }
}
// GET /api/fetchEmployee:
//   inside beforeMethod aspect        <- advice, because employeeHelperMethod() belongs to a @Service class
//   employee helper method called
// (fetchEmployee() itself is not advised: its class is a @RestController)
```

The distinction to keep straight: **`within` selects by the class's name or package, `@within` selects by an annotation on the class.** Neither looks at the individual method.

:::tip[🎯 Interview angle]
**"How would you apply an aspect to every method of every @Service class?"** Use `@within(org.springframework.stereotype.Service)`, which matches methods of classes carrying that annotation. `within(com.example.service..*)` does the same job by package.
:::

## 🟠 5. `@annotation`, `args`, `@args` and `target`

Four more designators select by different properties. Together with `execution` and `within` they make seven, and the lecture numbers them 1 to 7.

| # | Designator | Matches | Example from the notes |
|---|---|---|---|
| 4 | **`@annotation`** | Any method **annotated** with the given annotation | `@Before("@annotation(org.springframework.web.bind.annotation.GetMapping)")` advises every `@GetMapping` method |
| 5 | **`args`** | Methods whose **arguments** have the given types | `@Before("args(String, int)")`; for a class type use its full name: `args(com.conceptandcoding.learningspringboot.Employee)` |
| 6 | **`@args`** | Methods with a parameter whose **class is annotated** with the given annotation | `@Before("@args(org.springframework.stereotype.Service)")` |
| 7 | **`target`** | Methods called on an **instance of the given type**, including an interface | `@Before("target(com.conceptandcoding.learningspringboot.EmployeeUtil)")` or `target(...IEmployee)` |

Some notes on each:

- **`@annotation`** is the most useful one in practice, because it lets you invent your own marker annotation (`@Audited`, `@Timed`) and apply an aspect by simply putting it on a method. It is how `@Transactional`-style features are written.
- **`args`** looks at the *runtime arguments*. In the lecture `employeeHelperMethod(String str, int val)` is called with `"xyz"` and `123`, and `args(String, int)` makes the advice run.
- **`@args`** is about the *annotation on the parameter's class*: in the lecture `employeeHelperMethod(EmployeeDAO)` is advised because `EmployeeDAO` is a `@Service`.
- **`target`** is about the *object the method is invoked on*. With an interface `IEmployee` and two implementations (`TempEmployee`, `PermanentEmployee`), `target(IEmployee)` advises calls on **either**; the log in the lecture prints `inside beforeMethod aspect` and then `in temp Employee fetch method` for the injected temp bean.

:::tip[🎯 Interview angle]
**"How do you write a custom annotation that triggers an aspect?"** Define the annotation (retention `RUNTIME`, target `METHOD`), then use `@Around("@annotation(com.example.Timed)")` or `@Before(...)`. Any method carrying the annotation is advised, which is how annotation-driven features such as `@Transactional` work.
:::

## 🟠 6. Combining Pointcuts and Naming Them

Pointcut expressions can be combined with **`&&` (and)**, **`||` (or)** and **`!` (not)**. The lecture uses two aspects on a controller `EmployeeController` that is annotated `@RestController`:

```java title="Combining pointcuts" showLineNumbers
@Aspect @Component
public class LoggingAspect {

    @Before("execution(* com.conceptandcoding.learningspringboot.EmployeeController.*()) "
          + "&& @within(org.springframework.web.bind.annotation.RestController)")
    public void beforeAndMethod() { System.out.println("inside beforeAndMethod aspect"); }

    @Before("execution(* com.conceptandcoding.learningspringboot.EmployeeController.*()) "
          + "|| @within(org.springframework.stereotype.Component)")
    public void beforeOrMethod() { System.out.println("inside beforeOrMethod aspect"); }
}
// GET /api/fetchEmployee:
//   inside beforeAndMethod aspect       <- both parts of the && are true
//   inside beforeOrMethod aspect        <- at least one part of the || is true
```

When a pointcut is long or reused, give it a **name**. A **named pointcut** is a `@Pointcut` annotation on an empty method; advice then refers to it by the method name. The notes stress that the method body **always stays empty**, since only the annotation and the name matter:

```java title="Named pointcut" showLineNumbers
@Aspect @Component
public class LoggingAspect {

    // highlight-next-line
    @Pointcut("execution(* com.conceptandcoding.learningspringboot.EmployeeController.*())")
    public void customPointcutName() {
        // always stays empty
    }

    @Before("customPointcutName()")
    public void beforeMethod() { System.out.println("inside beforeMethod aspect"); }
}
// GET /api/fetchEmployee prints: inside beforeMethod aspect
```

Named pointcuts pay off when several advices share one rule, because the rule is written once, and they can be composed: `@Before("customPointcutName() && args(String)")`. They can also live in a dedicated class (`CommonPointcuts`) and be referenced by its qualified name from many aspects.

:::tip[🎯 Interview angle]
**"What is a named pointcut and why use one?"** A `@Pointcut`-annotated empty method whose name stands for an expression. Several advices (or other pointcuts) reference it by name, so the matching rule is defined once and can be combined with `&&`, `||` and `!`.
:::

## ⚙️ Going Deeper (The Pointcut Language)

### 🔴 Designators Spring AOP supports

Spring AOP supports a **subset** of AspectJ's pointcut language, limited to **method execution on Spring beans**: `execution`, `within`, `this`, `target`, `args`, `@target`, `@within`, `@annotation`, `@args` and the Spring-specific `bean(name)`. It cannot intercept field access, constructor calls or objects that are not Spring beans; for those you need full **AspectJ** with compile-time or load-time weaving.

### 🟠 `this` versus `target`

`target(Type)` tests the **real object** being called; `this(Type)` tests the **proxy** itself. They differ with JDK proxies, where the proxy implements only the interfaces: `this(ConcreteClass)` would not match, while `target(ConcreteClass)` would. Most code uses `target`.

### 🟠 `within` versus `execution`

`within(pkg..*)` selects by **declaring type** and is cheaper to write and read; `execution(...)` can also constrain return type, name and parameters. Prefer the narrowest designator that expresses your intent, and combine (`within(pkg..*) && @annotation(Audited)`) rather than writing one huge expression.

### 🟡 Cost and safety of broad pointcuts

A pointcut such as `execution(* *(..))` makes every bean method a candidate for proxying. That slows startup (every bean is checked), adds a proxy to everything, and can advise framework beans by accident. Always scope to your base package or a marker annotation.

:::danger[Interview Trap: "my aspect does nothing and there is no error"]
A pointcut that matches no method is not an error. Check the designator and wildcards (`(*)` versus `(..)`), the fully qualified class name, that the target is a **Spring bean** and not created with `new`, and that the aspect class has `@Component`. The table above shows a pattern for a different package matching nothing, silently.
:::

## 💻 Java Implementation

:::tip[Run it yourself]
Block 1 is plain Java, compiled and run on JDK 21: a small matcher that converts an `execution` expression (with `*` and `..`) to a regular expression and tests it against real method signatures, which produced the table in chapter 3. Blocks 2 to 5 are the Spring Boot code from your notes; Spring and Maven could not be downloaded in the environment used to write this page, so run them in your project and compare with the comments.
:::

### 1. An `execution` matcher

```java title="AopDemo.java (matcher)" showLineNumbers
// "<ret> <type>.<method>(<params>)" with  *  and  ..   compiled once into a regex
static Pattern compile(String expr) {
    int sp = expr.indexOf(' '), lp = expr.indexOf('(');
    String ret = expr.substring(0, sp), type = expr.substring(sp + 1, lp), params = expr.substring(lp + 1, expr.length() - 1);
    StringBuilder t = new StringBuilder();
    for (int i = 0; i < type.length(); i++) {
        if (type.startsWith("..", i)) { t.append("\\.(?:[^\\s(]*\\.)?"); i++; }   // .. = this package and below
        else if (type.charAt(i) == '.') t.append("\\.");
        else if (type.charAt(i) == '*') t.append("[^.\\s(]*");                    // * = exactly one item
        else t.append(Pattern.quote(String.valueOf(type.charAt(i))));
    }
    String p = params.equals("..") ? ".*" : params.equals("*") ? "[^,]+" : Pattern.quote(params);
    return Pattern.compile((ret.equals("*") ? "\\S+" : Pattern.quote(ret)) + " " + t + "\\(" + p + "\\)");
}
// A = String Employee.fetchEmployee()   B = String Employee.fetchEmployee(String)   C = void Employee.helper(String)
//  A:true  B:false C:false  execution(String Employee.fetchEmployee())
//  A:true  B:false C:false  execution(* Employee.fetchEmployee())
//  A:false B:false C:false  execution(void Employee.fetchEmployee())
//  A:false B:true  C:true   execution(* Employee.*(String))
//  A:false B:true  C:false  execution(String Employee.fetchEmployee(*))      <- (*) needs exactly one arg
//  A:true  B:true  C:false  execution(String Employee.fetchEmployee(..))
//  A:true  B:false C:false  execution(String com.conceptandcoding..fetchEmployee())
//  A:true  B:true  C:true   execution(* com.conceptandcoding..*(..))
//  A:false B:false C:false  execution(* com.other..*(..))                     <- no error, just no match
```

### 2. The demo controller and aspect

```java title="Employee.java and LoggingAspect.java" showLineNumbers
@RestController
@RequestMapping(value = "/api/")
public class Employee {
    @GetMapping(path = "/fetchEmployee")
    public String fetchEmployee() { return "item fetched"; }
}

@Component
@Aspect
public class LoggingAspect {
    @Before("execution(public String com.conceptandcoding.learningspringboot.Employee.fetchEmployee())")
    public void beforeMethod() { System.out.println("inside beforeMethod Aspect"); }
}
// inside beforeMethod Aspect
// (browser) item fetched
```

### 3. The wildcard ladder

```java title="execution() variations from the lecture" showLineNumbers
@Before("execution(* com.x.Employee.fetchEmployee())")             // any return type
@Before("execution(* com.x.Employee.*(String))")                   // any method with one String parameter
@Before("execution(String com.x.Employee.fetchEmployee(*))")       // fetchEmployee with exactly one parameter
@Before("execution(String com.x.Employee.fetchEmployee(..))")      // fetchEmployee with 0 or more parameters
@Before("execution(String com.x..fetchEmployee())")                // fetchEmployee() in the package and sub-packages
@Before("execution(String com.x..*())")                            // any no-arg String method in the package tree
```

### 4. The other designators

```java title="within, @within, @annotation, args, @args, target" showLineNumbers
@Before("within(com.x.Employee)")                                  // every method of the class
@Before("within(com.x..*)")                                        // every method in the package and sub-packages
@Before("@within(org.springframework.stereotype.Service)")         // methods of classes annotated @Service
@Before("@annotation(org.springframework.web.bind.annotation.GetMapping)")   // methods annotated @GetMapping
@Before("args(String, int)")                                       // methods called with a String and an int
@Before("@args(org.springframework.stereotype.Service)")           // a parameter whose class is @Service
@Before("target(com.x.IEmployee)")                                 // calls on any implementation of the interface
```

### 5. Combined and named pointcuts

```java title="LoggingAspect.java" showLineNumbers
@Pointcut("execution(* com.x.EmployeeController.*())")
public void customPointcutName() { }                               // always empty

@Before("customPointcutName() && @within(org.springframework.web.bind.annotation.RestController)")
public void both() { System.out.println("inside beforeAndMethod aspect"); }

@Before("customPointcutName() || @within(org.springframework.stereotype.Component)")
public void either() { System.out.println("inside beforeOrMethod aspect"); }
```

## 🧪 Predict the Output

<Predict n="1" title="Which signatures does (*) match?" output="B only: fetchEmployee(String); the no-arg fetchEmployee() is not matched">

```java
@Before("execution(String Employee.fetchEmployee(*))")
// methods: fetchEmployee()   and   fetchEmployee(String)
```

`(*)` means exactly one parameter of any type. The no-argument method has none, so it is not advised; only `fetchEmployee(String)` is (verified: A false, B true).

</Predict>

<Predict n="2" title="(..) versus (*)" output="Both fetchEmployee() and fetchEmployee(String) are matched">

```java
@Before("execution(String Employee.fetchEmployee(..))")
```

`(..)` accepts zero or more parameters, so both overloads match (verified: A true, B true).

</Predict>

<Predict n="3" title="A typo in the package" output="The advice never runs and there is no error">

```java
@Before("execution(* com.other..*(..))")      // the classes live in com.conceptandcoding
```

Nothing matches (verified: all false). Spring does not complain about a pointcut that selects no methods; the aspect is simply inert.

</Predict>

<Predict n="4" title="@within(Service) with a controller calling a service" output="inside beforeMethod aspect, then employee helper method called">

```java
@Before("@within(org.springframework.stereotype.Service)")
// controller (RestController) calls employeeUtil.employeeHelperMethod() (Service)
```

The advice runs for the `@Service` class's method, so the aspect line prints just before the helper's own line. The controller's `fetchEmployee()` is not advised because its class is not a `@Service` (output as in the lecture's log).

</Predict>

<Predict n="5" title="&& versus ||" output="Both lines print for the controller method">

```java
@Before("execution(* EmployeeController.*()) && @within(RestController)")     // beforeAndMethod
@Before("execution(* EmployeeController.*()) || @within(Component)")           // beforeOrMethod
```

The controller method satisfies both parts of the `&&` (it is in the class and the class is a `@RestController`), and at least one part of the `||`, so both advices run, printing `inside beforeAndMethod aspect` then `inside beforeOrMethod aspect` (as in the lecture's log).

</Predict>

<Predict n="6" title="target with an interface" output="inside beforeMethod aspect, then in temp Employee fetch method">

```java
@Before("target(com.x.IEmployee)")
// injected: @Qualifier("tempEmployee") IEmployee employeeObj; employeeObj.fetchEmployeeMethod();
```

`target(IEmployee)` matches calls on any implementation of the interface, so the advice runs before the `TempEmployee` method (as in the lecture's log). It would equally match `PermanentEmployee`.

</Predict>

## 🪜 Follow-up Ladder

<Ladder title="From the idea of AOP to writing pointcuts">
<Rung q="What is AOP and where does Spring use it?">

A way to apply cross-cutting behaviour (logging, transactions, security) around methods without editing them. Spring uses it for `@Transactional`, `@Cacheable`, `@Async` and method security.

</Rung>
<Rung q="What is the difference between an aspect, an advice and a pointcut?">

The aspect is the module (class). The advice is the action and when it runs (`@Before`, `@After`, `@Around`). The pointcut is the expression saying which methods it applies to.

</Rung>
<Rung q="Explain execution(* com.x..*(..)).">

Any return type, any class in package `com.x` and its sub-packages, any method name, any parameters: every method in that package tree.

</Rung>
<Rung q="How do within, @within, @annotation and target differ?">

`within` selects by class or package, `@within` by an annotation on the class, `@annotation` by an annotation on the method, and `target` by the type of the object the method is called on (including an interface).

</Rung>
<Rung q="Why might an aspect with a valid-looking pointcut never fire?">

The target is not a Spring bean (created with `new`), the aspect lacks `@Component`, the call is self-invocation inside the same class, the pointcut has a wrong package or `(*)` where `(..)` was meant, or the class is `final` and cannot be proxied. A non-matching pointcut gives no error.

</Rung>
</Ladder>

## 🚑 Production Scenarios

:::incident[Startup slows down and memory rises after adding a logging aspect]
**Symptom:** after introducing `@Before("execution(* *(..))")`, startup takes noticeably longer and stack traces are full of proxy frames.
**Why:** the pointcut matches every method of every bean, so every bean is checked and wrapped in a proxy, including framework and library beans.
**Fix:** narrow it to the application's base package (`execution(* com.company.app..*(..))`) or to a marker annotation.
**Prevention:** review aspect pointcuts like public APIs; keep them as narrow as the intent, and test that unrelated beans are not proxied.
:::

:::incident[The audit aspect works in dev and silently does nothing elsewhere]
**Symptom:** audit logs are missing after a refactor moved classes to a new package.
**Why:** the pointcut named the old package, so it now matches nothing; Spring does not warn about unmatched pointcuts.
**Fix:** update the pointcut, preferably to `@annotation(Audited)` so it follows the code instead of the package.
**Prevention:** add a test that calls an audited method and asserts the advice ran, and prefer annotation-based pointcuts over package names.
:::

:::incident[Aspect created but never applied]
**Symptom:** a new `@Aspect` class is written but no advice ever executes.
**Why:** the class has `@Aspect` but not `@Component`, so it is never registered as a bean.
**Fix:** add `@Component` (or register it with a `@Bean` method) and confirm `spring-boot-starter-aop` is on the classpath.
**Prevention:** keep a one-line startup test that asserts the aspect bean exists.
:::

## 🚨 Interview Gotchas & Edge Cases

:::warning[The Most Common Question]
**"What is AOP? Explain aspect, advice, pointcut and join point."** AOP separates cross-cutting concerns (logging, transactions, security) from business logic. An aspect is the module; the advice is the action; the pointcut is the expression selecting where; a join point is a point where advice can run, in Spring always a method invocation. Spring applies it through proxies.
:::

- **`@Aspect` is not enough.** Add `@Component` so the aspect is a bean.
- **Return type is mandatory in `execution`;** the access modifier is optional.
- **`(*)` is exactly one parameter, `(..)` is any number.** `(*)` does not match no-arg methods.
- **`..` in a package means the package and all sub-packages.**
- **Unmatched pointcuts do not raise errors.** The aspect is just inert.
- **`within` is by class or package, `@within` by class annotation, `@annotation` by method annotation.**
- **Named pointcut methods stay empty.**
- **Only Spring beans and method executions** are interceptable with Spring AOP; use AspectJ for anything else.
- **Order of `execution` operands in `&&` does not matter,** but make the expression readable and narrow.

## ⚡ Essential Interview Recall

A one-screen revision list. Every point is explained in the chapters above.

**Concepts**
- 🔴 AOP moves cross-cutting code (logging, transactions, security) out of business methods into aspects; benefits: reusability and maintainability.
- 🔴 Aspect = `@Aspect` + `@Component` class; advice = action + method; pointcut = expression; dependency `spring-boot-starter-aop`.
- 🟠 Spring itself uses AOP for `@Transactional`, `@Cacheable`, `@Async`, method security.

**Pointcut designators**
- 🔴 `execution(modifier? returnType pkg.Class.method(params))`: return type required; `*` one item, `..` zero or more; `(*)` one parameter, `(..)` any.
- 🔴 `within` (class or package), `@within` (class annotation), `@annotation` (method annotation), `args` (argument types), `@args` (annotated parameter class), `target` (the object's type, interfaces allowed).
- 🟠 Combine with `&&`, `||`, `!`; name a pointcut with `@Pointcut` on an empty method.
- 🟡 Spring AOP: method execution on beans only; `this` tests the proxy, `target` the real object; broad pointcuts slow startup; unmatched pointcuts fail silently.

:::speak[Explain AOP and how you select the methods to intercept]
Aspect-oriented programming is about taking cross-cutting concerns, such as logging, transaction management and security, out of the business methods and putting them in one reusable module called an aspect. In Spring I write a class with Aspect and Component, and inside it an advice, for example Before, which is the action and when it runs, plus a pointcut expression that says where. The pointcut starts with a designator. Execution is the most common: execution, optional access modifier, a required return type, then package, class, method and parameters, where a star matches exactly one item and two dots match zero or more, so star-paren in the parameters needs exactly one argument but dot-dot accepts any number. Within matches every method in a class or package, at-within matches classes carrying an annotation, at-annotation matches methods carrying an annotation, args matches argument types, and target matches calls on an object of a type, including an interface. I can combine them with and, or, and not, and give a long pointcut a name using Pointcut on an empty method. Spring implements all this with proxies, so it only works on Spring beans and method calls, and a pointcut that matches nothing fails silently, which is the first thing I check when an aspect does not fire.
:::
