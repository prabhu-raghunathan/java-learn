---
title: "AOP: Advice and Internals"
sidebar_position: 8
---

:::tip[TL;DR (30-Second Interview Pitch)]
**Advice** is the action an aspect takes at a **join point** (a method invocation): `@Before`, `@After`, `@AfterReturning`, `@AfterThrowing`, or `@Around`, which wraps the call and decides whether and when the real method runs through `ProceedingJoinPoint.proceed()`. Spring builds this with **proxies**: at startup it parses pointcuts once, finds beans they match, and replaces those beans with a **JDK dynamic proxy or a CGLIB subclass** that runs the advice chain around the real method. Because the proxy is the interception point, calls that bypass it (a method calling another method on `this`) are **not advised**.
:::

<PriorityKey />

:::info[Where this page sits]
**Before:** [AOP: Basics and Pointcuts](./07-aop-basics-and-pointcuts.md), which introduced aspects, pointcuts and the designators.
**This page:** advice types, join points and the internal proxy mechanism (Concept && Coding lecture 11, Part 2: typed slides and handwritten notes).
**Next:** the Web Layer group starts with filters and interceptors, which solve a similar problem for HTTP requests (see the [Web Layer roadmap](../03-web-layer/00-roadmap.md)).
:::

## 🧭 Start Here

The previous page answered *where* an aspect applies. This page answers *what it does and when* (the advice types) and *how it can possibly work* (the internals). That second question is the one interviewers love, because the lecture itself ends on two doubts that every thoughtful learner has: **how does the interception actually happen, and if I have thousands of pointcuts, is each of them checked on every method call?** The answers are a proxy built at startup and a cache of the matching results, and the lecture proves them by stepping through Spring's own source in a debugger.

The page has four parts. First the advice types, with `@Around` in depth because it is the most powerful and the easiest to get wrong. Second the vocabulary of a **join point**. Third the startup and request flow that creates and uses the proxy, with the two proxy kinds and their consequences. Fourth the traps that follow from "it is only a proxy": self-invocation, final classes and unadvised objects.

The implementation section extends the plain-Java simulation from the previous page with real `java.lang.reflect.Proxy` objects, so the behaviours described here (advice order, a forgotten return value, a skipped `proceed()`, a call that bypasses the proxy, a failed cast) are all verified output.

| New concept | One-line meaning |
|---|---|
| **`@Before` / `@After`** | Run before / after the method (`@After` always runs, like `finally`) |
| **`@AfterReturning` / `@AfterThrowing`** | Run only after a normal return / after an exception |
| **`@Around`** | Wraps the call; you invoke the real method yourself with `proceed()` |
| **`ProceedingJoinPoint`** | The handle in `@Around` advice; `proceed()` runs the target |
| **Join point** | The point where the actual method invocation happens |
| **Proxy** | The object Spring injects in place of the bean; it runs advice around the target |
| **JDK dynamic proxy** | A proxy implementing the bean's interfaces |
| **CGLIB proxy** | A generated subclass of the bean's class (code-generation library) |
| **Self-invocation** | A method calling another method of the same object, which bypasses the proxy |

:::analogy[A personal assistant answering your phone]
You (the target) never take calls directly. Your assistant (the proxy) answers: before connecting, they may check who is calling (`@Before`); they may take over completely and decide whether to put the caller through (`@Around`); and afterwards they log the call (`@After`). Someone who walks straight into your office (a call on `this`) skips the assistant entirely.
:::

## 🔴 1. The Advice Types

**Advice** is "an action which is taken `@Before` or `@After` or `@Around` the method execution". The lecture demonstrates `@Before` (previous page) and `@Around`, and describes `@After` as simple. In practice there are five, and you should know all of them:

| Advice | Runs | Typical use | Can change the result? |
|---|---|---|---|
| `@Before` | Before the method | Logging, argument checks, authorisation | No (can stop it only by throwing) |
| `@After` | After the method, **always**, like `finally` | Releasing resources, final logging | No |
| `@AfterReturning(returning = "r")` | After a **normal** return | Auditing the result | No (sees the value) |
| `@AfterThrowing(throwing = "ex")` | After an **exception** | Error reporting, alerting | No (exception continues) |
| **`@Around`** | **Before and after**, wrapping the call | Timing, caching, retry, transactions | **Yes** |

Every advice method may take a **`JoinPoint`** first parameter to inspect the call: `joinPoint.getSignature()` for the method, `joinPoint.getArgs()` for the arguments, `joinPoint.getTarget()` for the real object. `@Around` advice takes a `ProceedingJoinPoint` instead, which adds `proceed()`.

```java title="After advices" showLineNumbers
@AfterReturning(pointcut = "execution(* com.x.Employee.*(..))", returning = "result")
public void afterReturning(JoinPoint jp, Object result) {
    System.out.println(jp.getSignature().getName() + " returned " + result);
}

@AfterThrowing(pointcut = "execution(* com.x.Employee.*(..))", throwing = "ex")
public void afterThrowing(JoinPoint jp, Exception ex) {
    System.out.println(jp.getSignature().getName() + " failed: " + ex.getMessage());
}

@After("execution(* com.x.Employee.*(..))")
public void afterFinally(JoinPoint jp) {
    System.out.println("done with " + jp.getSignature().getName());     // runs on success and on failure
}
```

:::tip[🎯 Interview angle]
**"What are the advice types in Spring AOP?"** `@Before`, `@After` (always, like finally), `@AfterReturning` (only on success, can read the return value), `@AfterThrowing` (only on exception, can read it) and `@Around`, which wraps the call and is the only one that can change the result or skip the method.
:::

## 🔴 2. `@Around`: Wrapping the Method

`@Around` "surrounds the method execution (before and after both)". Unlike the others, it does not run *alongside* the method; it **replaces the call**. The advice receives a `ProceedingJoinPoint`, and the real method runs only when the advice calls `joinPoint.proceed()`. Everything before that line is "before" logic, everything after is "after" logic.

```java title="LoggingAspect.java" showLineNumbers
@Aspect
@Component
public class LoggingAspect {

    // highlight-next-line
    @Around("execution(* com.conceptandcoding.learningspringboot.EmployeeUtil.*())")
    public void aroundMethod(ProceedingJoinPoint joinPoint) throws Throwable {
        System.out.println("inside before Method aspect");
        // highlight-next-line
        joinPoint.proceed();                                   // the real employeeHelperMethod() runs here
        System.out.println("inside after Method aspect");
    }
}
// GET /api/fetchEmployee:
//   inside before Method aspect
//   employee helper method called        <- the target, between the two lines
//   inside after Method aspect
```

Because `@Around` controls the call, it carries responsibilities that the simpler advices do not have. Three rules matter, and the simulation in the implementation section reproduces each one:

1. **Return the result of `proceed()`.** If the target returns a value and the advice does not return it, the caller receives `null` (or a `NullPointerException` for a primitive). The lecture's example returns `void`, which hides the problem.
2. **`proceed()` is optional.** If you never call it, the target is **skipped** and your advice's return value is what the caller gets. This is what a cache or a feature flag does on purpose.
3. **Declare `throws Throwable`.** `proceed()` can throw anything, and the advice should usually let it propagate (or catch it deliberately, for a retry).

A typical production use is timing:

```java title="Timing every service call" showLineNumbers
@Around("within(com.company.app.service..*)")
public Object time(ProceedingJoinPoint pjp) throws Throwable {
    long t0 = System.nanoTime();
    try {
        return pjp.proceed();                                  // always return the real result
    } finally {
        long ms = (System.nanoTime() - t0) / 1_000_000;
        System.out.println(pjp.getSignature() + " took " + ms + " ms");
    }
}
```

:::analogy[A relay runner and the baton]
`proceed()` is handing the baton to the real runner. If you never hand it over, the race (the target method) never happens. If you take it back from the runner but do not give the finishing result to the judge (the caller), the judge records nothing.
:::

:::tip[🎯 Interview angle]
**"What is special about @Around advice?"** It receives a `ProceedingJoinPoint` and controls the invocation: the target runs only when it calls `proceed()`, it must return the result, and it can skip the call, change the arguments or result, retry, or catch exceptions. That power makes it the basis of `@Transactional`, `@Cacheable` and retry.
:::

## 🔴 3. Join Point

A **join point** is, in the notes' words, "generally considered a point where the **actual method invocation happens**". It is a *place in the running program* where advice could be applied, while a pointcut is the *selection* of the join points you actually want. A useful way to hold it: **the join point is every method call that exists; the pointcut chooses some of them; the advice is what happens at the chosen ones.**

In full AspectJ, join points can also be field reads, constructor calls and exception handlers. **In Spring AOP a join point is always a method execution on a Spring bean**, which is why the `JoinPoint` object gives you `getSignature()` and `getArgs()` for exactly one method call.

| Term | Question it answers | Example |
|---|---|---|
| Join point | *Where could advice run?* | Any invocation of `fetchEmployee()` |
| Pointcut | *Where should it run?* | `execution(* Employee.*(..))` |
| Advice | *What runs there, and when?* | `@Before` printing a log line |
| Aspect | *The module that groups them* | `LoggingAspect` |

:::tip[🎯 Interview angle]
**"What is the difference between a join point and a pointcut?"** A join point is a point in execution where advice can be applied (in Spring, a method invocation). A pointcut is an expression that selects which join points the advice actually applies to.
:::

## 🔴 4. How AOP Works Internally

Two questions end the lecture: *how does the interception work*, and *with thousands of pointcuts, is every call matched against all of them?* The answer is a two-phase design: **expensive work once at startup, cheap work per call.**

**Phase 1: application startup.** The lecture lists six steps, which map to Spring's real classes:

| # | Step | What happens |
|---|---|---|
| 1 | Find `@Aspect` classes | The auto-proxy creator collects aspect beans and turns each advice method into an **advisor** |
| 2 | **Parse** the pointcut expressions | AspectJ's pointcut parser (the lecture shows `PointcutParser`) converts each string into a pointcut object |
| 3 | Store the parsed form in an efficient structure or cache | So matching later does not re-parse text |
| 4 | Look at the application beans (`@Component`, `@Service`, `@Controller`, ...) | Each bean is visited as it is created |
| 5 | **Check eligibility**: does any pointcut match any method of this bean? | Done by `AbstractAutoProxyCreator` |
| 6 | If yes, **create a proxy** (JDK dynamic or CGLIB) | The proxy, not the original, is registered and injected |

The mechanism behind steps 4 to 6 is a **`BeanPostProcessor`**. The auto-proxy creator is a `BeanPostProcessor` that, after each bean is initialised, asks "do any advisors apply to this bean's class?". If none do, the original bean is returned; if some do, a proxy wrapping the bean is returned in its place. That is why every consumer of the bean receives the proxy without knowing it.

**Phase 2: a request arrives.** The caller invokes a method on what it believes is the bean, but is actually the proxy. In the lecture's debugger session the proxy's `intercept`/`invoke` method does the following, step by step:

1. Gets the **list of advice** for this method (before, after, around) from a cache (built the first time this method is called).
2. Creates an invocation object (Spring's `ReflectiveMethodInvocation`) holding that chain and a **counter** (the current index).
3. `proceed()` on the invocation runs the **next** item in the chain. A `@Before` interceptor runs the advice, then calls `proceed()` again, which advances the counter.
4. When the counter reaches the end of the chain, the **real method** is invoked by reflection (the "join point").
5. Control returns back up the chain, so `@After` interceptors run on the way out.

This is the same shape as a **filter chain** or the interceptors in the Web Layer group: each element does its piece and calls "next".

```mermaid
flowchart TB
    S["Startup"] --> S1["Parse pointcuts once"]
    S1 --> S2["For each bean: any pointcut matches?"]
    S2 -- "no" --> S3["Register the original bean"]
    S2 -- "yes" --> S4["Register a PROXY wrapping the bean"]
    R["Request: caller invokes a method"] --> P["Proxy.invoke"]
    P --> C["Advice chain for this method<br/>(cached after first use)"]
    C --> A1["Before advice"]
    A1 --> T["Real method on the target"]
    T --> A2["After advice"]
    A2 --> RET["Return to the caller"]
```

So the answer to the second doubt is: **pointcuts are not re-evaluated on every call.** Parsing happens once per expression, eligibility is decided once per bean, and the advice chain per method is cached, so a call does a lookup and an index walk, not a thousand matches. The simulation proves the shape of this: with a per-method cache, **1000 calls evaluated the pointcut exactly once**.

:::tip[🎯 Interview angle]
**"How does Spring AOP work internally?"** At startup the aspects' pointcuts are parsed, an auto-proxy `BeanPostProcessor` checks each bean against them, and for matching beans it registers a JDK or CGLIB proxy instead. At runtime the proxy looks up the cached advice chain and walks it, calling the real method at the end. Matching is done once, not per call.
:::

## 🔴 5. JDK Dynamic Proxy versus CGLIB

Both proxy kinds do the same job, and the lecture says Spring picks "JDK Dynamic proxy or CGLIB proxy". The difference is *how they are made* and therefore *what they can and cannot do*:

| | JDK dynamic proxy | CGLIB proxy |
|---|---|---|
| Built from | The bean's **interfaces** (`java.lang.reflect.Proxy`) | A generated **subclass** of the bean's class (CGLIB is a code-generation library) |
| Requires | The bean implements at least one interface | A non-`final` class and non-`final` methods; a usable constructor |
| Injectable as | The **interface type only** | The class type or any supertype |
| Intercepts | Interface methods only | Public (and protected, package) methods the subclass can override |
| Spring Boot default | No | **Yes**: `spring.aop.proxy-target-class=true` (Boot 2.0 and later) |

The consequence of the left column is a classic failure, and it is verified in the simulation: a JDK proxy is an instance of the **interface**, not of the **class**, so injecting by the concrete class fails with `ClassCastException` (Spring reports it as a "BeanNotOfRequiredTypeException: ... is a JDK dynamic proxy"). This happens when proxying is forced to interfaces; under Boot's CGLIB default you can still inject by class, but the class must then be non-`final`.

:::tip[🎯 Interview angle]
**"JDK dynamic proxy or CGLIB, and which does Spring Boot use?"** A JDK proxy implements the target's interfaces and can only be injected as an interface; CGLIB generates a subclass, so it needs a non-final class and methods. Spring Boot defaults to CGLIB (`proxyTargetClass=true`), so even classes without interfaces are advised.
:::

## 🟠 6. The Traps That Follow from "It Is Only a Proxy"

Everything in AOP happens in the proxy, so anything that does not go through the proxy is invisible to it. Four traps follow directly.

**Self-invocation.** When a method of a bean calls another method of the **same bean** (`this.helper()`), the call goes straight to the target object and **skips the proxy**, so no advice runs. The simulation shows it: an external call to `helper(..)` prints `>>> ADVICE on helper()`, while `callsOwnHelper()` calling `helper(..)` internally does not. This is also why `@Transactional`, `@Cacheable` and `@Async` "do nothing" when called from another method of the same class. Fixes: move the method to **another bean** (best), inject the bean into itself (`@Lazy @Autowired Self self`), obtain the proxy with `AopContext.currentProxy()` (needs `exposeProxy = true`), or use AspectJ weaving.

**Objects that are not Spring beans.** An object created with `new` is not wrapped; no startup post-processing ever saw it.

**Methods that cannot be overridden.** With CGLIB, `final` and `private` methods and `final` classes cannot be intercepted. A `private` method is never advised even in a normal call.

**Advice that swallows the result.** An `@Around` that does not return the proxied value breaks callers (covered above).

:::danger[Interview Trap: "why is my @Transactional not working?"]
The most common cause is self-invocation: `methodA()` in the same class calls `methodB()`, which is `@Transactional`. The call is `this.methodB()`, which never goes through the proxy, so no transaction is opened. Move `methodB()` into a different bean, or call it through the proxy.
:::

## ⚙️ Going Deeper (Spring's Proxy Machinery)

### 🔴 Auto-proxy creation

`AnnotationAwareAspectJAutoProxyCreator` (a subclass of `AbstractAutoProxyCreator`) is registered by Spring Boot's `AopAutoConfiguration` when `spring-boot-starter-aop` is present, which is the effect of `@EnableAspectJAutoProxy`. Its `postProcessAfterInitialization` calls `wrapIfNecessary`: look up applicable advisors for the bean class; if there are none, remember that in a cache (`advisedBeans`) and return the bean; otherwise call `createProxy` and return the proxy. The "eligible or not" decision is therefore **made once per bean**.

### 🟠 The advice chain and the counter

The proxy callback (`JdkDynamicAopProxy.invoke`, or CGLIB's `DynamicAdvisedInterceptor.intercept`) fetches the interceptor chain for the method (cached per method), builds a `ReflectiveMethodInvocation`, and calls `proceed()`. Each interceptor (for example `MethodBeforeAdviceInterceptor`, `AfterReturningAdviceInterceptor`, `AspectJAroundAdvice`) does its work and calls `proceed()` on the invocation, which increments the index. At the end of the chain `invokeJoinpoint()` calls the target through reflection. This is the "counter ++" in your debugger notes, and it is a textbook **chain of responsibility**.

### 🟠 Ordering of several aspects

When several advices apply to one method, run order is defined by `@Order` (or `Ordered`) on the aspect classes: the **lowest value has the highest precedence**, running first on the way in and last on the way out. Within one aspect, advice types have a fixed precedence. Without `@Order`, the order between two aspects is undefined, so never depend on it.

### 🟠 Spring AOP versus AspectJ

Spring AOP is **proxy based, runtime weaving**, limited to method execution on beans, and has no compile step. **AspectJ** weaves bytecode at compile or load time, so it can advise field access, constructors, `this` calls and non-beans, at the cost of a build plugin or a Java agent. Spring borrows AspectJ's annotations and pointcut language, which is why `@Aspect` and `@Before` come from the `org.aspectj` packages.

### 🟡 Performance and observability

A proxied call costs a few extra method invocations and, for `@Around`, a reflection call. That is negligible for service methods, but a pointcut on hot, tiny methods adds up. Stack traces show frames such as `$$SpringCGLIB$$` and `ReflectiveMethodInvocation.proceed`; recognising them tells you advice is running.

## 💻 Java Implementation

:::tip[Run it yourself]
Block 1 is plain Java, compiled and run on JDK 21, using real `java.lang.reflect.Proxy` objects and a per-method match cache to mirror Spring's design; every output shown is a real run. Blocks 2 to 4 are the Spring Boot code from your notes; Spring and Maven could not be downloaded in the environment used to write this page, so run them in your project and compare with the comments.
:::

### 1. A proxy with advice, caching and bypass behaviour

```java title="AopDemo.java (proxy)" showLineNumbers
static int matchChecks = 0;
static Object proxy(Object target, Pattern pc, Advice advice) {
    Map<Method, Boolean> cache = new HashMap<>();                                  // matching result cached per method
    return Proxy.newProxyInstance(target.getClass().getClassLoader(), target.getClass().getInterfaces(), (p, m, a) -> {
        Method real = target.getClass().getMethod(m.getName(), m.getParameterTypes());
        boolean hit = cache.computeIfAbsent(real, k -> { matchChecks++; return pc.matcher(sig(k)).matches(); });
        if (!hit) return real.invoke(target, a);                                   // not matched: call straight through
        return advice.apply(() -> real.invoke(target, a));                         // matched: advice decides when to proceed
    });
}

// @Before:  inside beforeMethod Aspect                   -> item fetched
// @Around:  inside before Method aspect / inside after Method aspect   -> item fetched
// @Around that forgets to return the result:  caller receives: null
// @Around that never calls proceed():        caller receives: blocked by aspect
// cache:    1000 calls, pointcut evaluated 1 time(s)
// bypass:   external call advised.helper(..)  -> >>> ADVICE on helper()   then   employee helper method called
//           self-invocation (this.helper(..)) -> employee helper method called       (no ADVICE line)
// proxy:    is a JDK proxy: true, instanceof IEmployee: true, instanceof Employee: false
//           (Employee) proxy -> ClassCastException
```

### 2. `@Around` from the lecture

```java title="LoggingAspect.java (@Around)" showLineNumbers
@Aspect
@Component
public class LoggingAspect {

    @Around("execution(* com.conceptandcoding.learningspringboot.EmployeeUtil.*())")
    public void aroundMethod(ProceedingJoinPoint joinPoint) throws Throwable {
        System.out.println("inside before Method aspect");
        joinPoint.proceed();
        System.out.println("inside after Method aspect");
    }
}
// inside before Method aspect
// employee helper method called
// inside after Method aspect
```

### 3. The safe `@Around` for methods that return a value

```java title="❌ forgetting to return the result" showLineNumbers
@Around("execution(* com.x.Employee.fetchEmployee())")
public Object bad(ProceedingJoinPoint pjp) throws Throwable {
    // error-next-line
    pjp.proceed();                       // ❌ result thrown away
    return null;                         // the caller now gets null instead of "item fetched"
}
```

```java title="✅ returning the proceed() result" showLineNumbers
@Around("execution(* com.x.Employee.fetchEmployee())")
public Object good(ProceedingJoinPoint pjp) throws Throwable {
    // success-next-line
    return pjp.proceed();                // ✅ the caller receives the real result
}
```

### 4. Self-invocation and its fix

```java title="❌ self-invocation bypasses the proxy" showLineNumbers
@Service
public class OrderService {

    public void placeOrder() {
        // error-next-line
        this.audit();                    // ❌ direct call on the target: no advice, no @Transactional
    }

    @Transactional
    public void audit() { ... }
}
```

```java title="✅ move the advised method to another bean" showLineNumbers
@Service
public class AuditService {
    @Transactional
    public void audit() { ... }
}

@Service
public class OrderService {
    @Autowired AuditService auditService;

    public void placeOrder() {
        // success-next-line
        auditService.audit();            // ✅ a call on the proxy, so advice runs
    }
}
```

## 🧪 Predict the Output

<Predict n="1" title="@Around with proceed in the middle" output="inside before Method aspect, then the target's line, then inside after Method aspect">

```java
@Around("execution(* EmployeeUtil.*())")
public void around(ProceedingJoinPoint jp) throws Throwable {
    System.out.println("inside before Method aspect");
    jp.proceed();
    System.out.println("inside after Method aspect");
}
```

The target runs when `proceed()` is called, so its output sits between the two advice lines (verified with the simulated proxy).

</Predict>

<Predict n="2" title="@Around that discards the result" output="The caller receives null">

```java
@Around("execution(* Employee.fetchEmployee())")
public Object around(ProceedingJoinPoint jp) throws Throwable {
    jp.proceed();
    return null;
}
```

The real method ran and returned `"item fetched"`, but the advice returned `null`, so that is what the caller gets (verified).

</Predict>

<Predict n="3" title="@Around that never proceeds" output="The caller receives: blocked by aspect; the target never runs">

```java
@Around("execution(* Employee.*(..))")
public Object around(ProceedingJoinPoint jp) { return "blocked by aspect"; }
```

Without `proceed()` the target method is skipped and the advice's own return value is the result (verified).

</Predict>

<Predict n="4" title="A call from inside the same object" output="employee helper method called, with no ADVICE line">

```java
// advice on helper(); callsOwnHelper() calls this.helper() internally
raw.callsOwnHelper();
```

`this.helper()` is a direct call on the target and never goes through the proxy, so no advice runs. An external call to `advised.helper(..)` prints `>>> ADVICE on helper()` first (verified).

</Predict>

<Predict n="5" title="1000 calls to one advised method" output="The pointcut is evaluated 1 time">

```java
for (int i = 0; i < 1000; i++) cached.fetchEmployee();
// matchChecks counts pointcut evaluations
```

The match result is cached per method, so the expression is evaluated once and the other 999 calls reuse it (verified). Spring caches eligibility per bean and the advice chain per method in the same spirit.

</Predict>

<Predict n="6" title="Casting a JDK proxy to the class" output="ClassCastException; the proxy is an IEmployee, not an Employee">

```java
IEmployee advised = (IEmployee) proxy(raw, ...);
Employee e = (Employee) (Object) advised;
```

A JDK dynamic proxy implements the interfaces only, so it is an instance of `IEmployee` and not of `Employee` (verified: `instanceof Employee` is `false` and the cast throws).

</Predict>

## 🪜 Follow-up Ladder

<Ladder title="From advice types to the proxy">
<Rung q="What advice types exist?">

`@Before`, `@After`, `@AfterReturning`, `@AfterThrowing` and `@Around`. `@After` always runs; the two `After...` variants run on success or on exception respectively; `@Around` wraps the call.

</Rung>
<Rung q="What must @Around do, and what can it do that the others cannot?">

It must call `proceed()` and return its result (and declare `throws Throwable`). Unlike the others it can skip the method, change arguments or the result, retry and catch exceptions.

</Rung>
<Rung q="How does Spring AOP intercept a method?">

It replaces matching beans with a JDK dynamic proxy or CGLIB subclass created at startup; calls to the proxy run the cached advice chain, ending with the real method.

</Rung>
<Rung q="With thousands of pointcuts, is every call matched against all of them?">

No. Pointcuts are parsed once, bean eligibility is decided once at startup by the auto-proxy creator, and the advice chain per method is cached, so a call walks a precomputed chain.

</Rung>
<Rung q="Why does @Transactional not work on a method called from the same class, and how do you fix it?">

The call is `this.method()`, which bypasses the proxy, so no advice runs. Move the method to another bean, call through an injected proxy of itself, use `AopContext.currentProxy()`, or switch to AspectJ weaving.

</Rung>
</Ladder>

## 🚑 Production Scenarios

:::incident[Transaction never opens]
**Symptom:** data is saved partially after a failure; the logs show no rollback although the method is `@Transactional`.
**Why:** a non-transactional method in the same class calls the transactional one with `this`, so the proxy (which opens the transaction) is bypassed.
**Fix:** move the transactional method to a separate bean, or call it through the proxy.
**Prevention:** keep `@Transactional` on public methods of beans called from other beans, add an integration test that asserts rollback, and review `this.` calls to annotated methods.
:::

:::incident[Endpoints suddenly return null after adding a timing aspect]
**Symptom:** after adding an `@Around` aspect for timing, several endpoints return empty bodies or throw `NullPointerException`.
**Why:** the advice called `proceed()` but returned `void` or `null` instead of the result.
**Fix:** change the method to return `Object` and `return pjp.proceed()`, with the timing in a `finally` block.
**Prevention:** write `@Around` advice from a template that always returns the `proceed()` result, and test with a method that returns a value.
:::

:::incident[ClassCastException or BeanNotOfRequiredTypeException after enabling an aspect]
**Symptom:** after introducing an aspect, startup fails because a bean cannot be injected as its concrete class ("is a JDK dynamic proxy").
**Why:** proxying was configured for interfaces (`proxyTargetClass=false`), so the injected bean is an interface proxy.
**Fix:** inject the interface, or set `spring.aop.proxy-target-class=true` (the Boot default) so CGLIB subclasses are used.
**Prevention:** depend on interfaces where possible, and check for `final` classes and methods, which CGLIB cannot intercept.
:::

## 🚨 Interview Gotchas & Edge Cases

:::warning[The Most Common Question]
**"How does Spring AOP work internally, and why does @Transactional fail on self-invocation?"** At startup pointcuts are parsed and an auto-proxy `BeanPostProcessor` wraps matching beans in a JDK or CGLIB proxy; calls reach the real method only through the proxy's cached advice chain. A method calling another on `this` skips the proxy, so no advice, including the transaction, is applied.
:::

- **`@After` runs even on exceptions** (like `finally`); `@AfterReturning` only on success.
- **`@Around` must return the result of `proceed()`** and declare `throws Throwable`.
- **Not calling `proceed()` skips the target method.**
- **Self-invocation, `new` objects, `private` and `final` methods are not advised.**
- **A JDK proxy is not an instance of the class;** inject the interface or use CGLIB.
- **Spring Boot defaults to CGLIB** (`proxyTargetClass=true`); classes and methods must be non-`final`.
- **Matching is done once;** advice chains are cached.
- **Use `@Order` to order aspects;** the lowest value runs first on the way in.
- **Spring AOP is method execution on beans only;** field access and constructors need AspectJ.
- **A join point in Spring is always a method invocation.**

## ⚡ Essential Interview Recall

A one-screen revision list. Every point is explained in the chapters above.

**Advice**
- 🔴 Five types: `@Before`, `@After` (always), `@AfterReturning`, `@AfterThrowing`, `@Around`; `JoinPoint` gives signature, args and target.
- 🔴 `@Around` receives `ProceedingJoinPoint`; the target runs only on `proceed()`; return its result; it can skip, retry and change values.
- 🔴 Join point = the method invocation; pointcut selects join points; advice acts at them.

**Internals**
- 🔴 Startup: parse pointcuts, auto-proxy `BeanPostProcessor` checks each bean, matching beans get a proxy; request: proxy walks a cached advice chain to the target.
- 🔴 JDK dynamic proxy (interfaces) versus CGLIB (subclass; non-final; Boot default `proxyTargetClass=true`).
- 🟠 Matching is not repeated per call: eligibility cached per bean, chain cached per method.
- 🟠 Order several aspects with `@Order` (lowest first on the way in).

**Traps**
- 🔴 Self-invocation bypasses the proxy (`@Transactional`, `@Cacheable`, `@Async` fail): use another bean.
- 🟠 Non-beans, `private`/`final` methods and `final` classes are not advised.
- 🟡 Spring AOP (proxies, runtime) versus AspectJ (bytecode weaving, any join point).

:::speak[How does Spring AOP work under the hood?]
Spring AOP is built on proxies. At startup, Spring finds the aspect classes, parses their pointcut expressions once using AspectJ's parser, and stores them. Then a BeanPostProcessor, the auto-proxy creator, looks at every bean as it is created and checks whether any pointcut matches one of its methods. If none does, the original bean is used. If some do, Spring registers a proxy in its place, either a JDK dynamic proxy that implements the interfaces or a CGLIB subclass, and Spring Boot defaults to CGLIB. When a request comes, the caller is actually calling the proxy, which fetches the cached advice chain for that method and walks it with an index: before advice, then the real method at the join point, then after advice. For around advice, the real method only runs when the advice calls proceed, and it must return the result. So matching is done once, not on every call. The catch is that only calls through the proxy are advised: a method calling another method on this skips the proxy, which is why a transactional method called from the same class does not open a transaction. The same goes for objects created with new, and for private or final methods.
:::
