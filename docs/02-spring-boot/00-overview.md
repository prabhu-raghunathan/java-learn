---
title: "Overview"
sidebar_position: 1
---

:::tip[About this tab]
Spring Boot notes built lecture by lecture from the Concept && Coding course, enriched to interview depth. Pages marked **Available** are ready; the rest are planned.
:::

| Group | Status | Pages |
|---|---|---|
| **Core Container** | Available | [Introduction and Setup](./01-core-container/01-introduction-and-setup.md), [Maven and Lifecycle](./01-core-container/02-maven-and-lifecycle.md), [Annotations](./01-core-container/03-annotations.md), [Bean and Lifecycle](./01-core-container/04-bean-and-lifecycle.md), [Dependency Injection](./01-core-container/05-dependency-injection.md), [Bean Scopes](./01-core-container/06-bean-scopes.md), [AOP: Basics and Pointcuts](./01-core-container/07-aop-basics-and-pointcuts.md), [AOP: Advice and Internals](./01-core-container/08-aop-advice-and-internals.md) |
| **Configuration** | In progress | [Dynamic Bean Initialization](./02-configuration/01-dynamic-beans.md), [@ConditionalOnProperty](./02-configuration/02-conditional-on-property.md), [Profiles](./02-configuration/03-profiles.md); next: `@ConfigurationProperties` |
| **Web Layer** | Planned | Interceptors, filters, response codes, HATEOAS, exception handling |
| **Data and JPA** | Planned | JPA architecture, entities, associations, queries, caching |
| **Security** | Planned | Authentication, JWT, OAuth2, authorization, common attacks |
| **Production and Monitoring** | Planned | Actuator |

## Suggested reading order

1. Core Container, top to bottom: each page builds on the previous one.
2. Configuration, then Web Layer (how a request travels), then Data and JPA.
3. Security and Production last, since they sit on top of everything else.
