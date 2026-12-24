#import "MILGraphImporter.h"

static NSString *const kBinaryPoint = @"ANEBinaryPoint";

/// The value of a token of decimal digits, or -1 when it has any other character
/// or does not fit the field. Stopping above 31 also rules out overflow.
static NSInteger binaryPointFromDigits(NSString *digits) {
    NSInteger value = 0;
    for (NSUInteger i = 0; i < digits.length; ++i) {
        const unichar digit = [digits characterAtIndex:i];
        if (digit < '0' || digit > '9') return -1;
        value = value * 10 + (digit - '0');
        if (value > 31) return -1;
    }
    return value < 4 ? -1 : value;
}

@implementation MILGraphImporter

+ (ANEElementType)elementTypeForName:(NSString *)name {
    if ([name isEqualToString:@"fp16"]) return ANEElementTypeFP16;
    if ([name isEqualToString:@"fp32"]) return ANEElementTypeFP32;
    if ([name isEqualToString:@"int8"]) return ANEElementTypeInt8;
    if ([name isEqualToString:@"int32"]) return ANEElementTypeInt32;
    if ([name isEqualToString:@"uint64"]) return ANEElementTypeUInt64;
    if ([name isEqualToString:@"bool"]) return ANEElementTypeBool;
    if ([name isEqualToString:@"string"]) return ANEElementTypeString;
    if ([name isEqualToString:@"uint8"]) return ANEElementTypeUInt8;
    if ([name isEqualToString:@"int4"]) return ANEElementTypeInt4;
    if ([name isEqualToString:@"uint4"]) return ANEElementTypeUInt4;
    if ([name isEqualToString:@"uint1"]) return ANEElementTypeUInt1;
    if ([name isEqualToString:@"uint2"]) return ANEElementTypeUInt2;
    if ([name isEqualToString:@"uint3"]) return ANEElementTypeUInt3;
    if ([name isEqualToString:@"uint6"]) return ANEElementTypeUInt6;
    return ANEElementTypeInvalid;
}

+ (ANEValueType *)importType:(MILTypeSyntax *)type
                 diagnostics:(ANEDiagnosticEngine *)diagnostics
                       range:(ANESourceRange)range {
    BOOL tensor = [type.name isEqualToString:@"tensor"];
    NSString *elementName = tensor && type.typeArguments.count
        ? type.typeArguments[0].name : type.name;
    ANEElementType elementType = [self elementTypeForName:elementName];
    if (elementType == ANEElementTypeInvalid) {
        [diagnostics emitSeverity:ANEDiagnosticSeverityError
                            code:@"mil.import.unsupported-type"
                         message:[NSString stringWithFormat:
                            @"unsupported MIL type '%@'", elementName]
                           range:range];
        return nil;
    }
    return [[ANEValueType alloc]
        initWithKind:tensor ? ANEValueTypeKindTensor : ANEValueTypeKindScalar
        elementType:elementType shape:tensor ? type.dimensions : @[]];
}

+ (ANEGraphArgument *)importExpression:(MILExpressionSyntax *)expression
                                symbols:(NSDictionary<NSString *, ANEGraphValue *> *)symbols
                            diagnostics:(ANEDiagnosticEngine *)diagnostics {
    if (expression.kind == MILExpressionKindIdentifier) {
        if ([expression.atom isEqualToString:@"true"] ||
            [expression.atom isEqualToString:@"false"]) {
            return [[ANEGraphArgument alloc]
                initWithKind:ANEGraphArgumentKindBoolean text:expression.atom
                value:nil calleeName:nil calleeValueType:nil
                callArguments:@[] elements:@[]
                range:expression.range];
        }
        ANEGraphValue *value = symbols[expression.atom];
        if (!value) {
            [diagnostics emitSeverity:ANEDiagnosticSeverityError
                                code:@"mil.import.unknown-value"
                             message:[NSString stringWithFormat:
                                @"unknown SSA value '%@'", expression.atom]
                               range:expression.range];
            return nil;
        }
        return [[ANEGraphArgument alloc] initWithKind:ANEGraphArgumentKindValue
            text:nil value:value calleeName:nil calleeValueType:nil
            callArguments:@[] elements:@[]
            range:expression.range];
    }
    ANEGraphArgumentKind kind;
    switch (expression.kind) {
        case MILExpressionKindInteger: kind = ANEGraphArgumentKindInteger; break;
        case MILExpressionKindFloatingPoint:
            kind = ANEGraphArgumentKindFloatingPoint; break;
        case MILExpressionKindString: kind = ANEGraphArgumentKindString; break;
        case MILExpressionKindList: kind = ANEGraphArgumentKindList; break;
        case MILExpressionKindTuple: kind = ANEGraphArgumentKindTuple; break;
        case MILExpressionKindDictionary:
            kind = ANEGraphArgumentKindDictionary; break;
        case MILExpressionKindCall: kind = ANEGraphArgumentKindCall; break;
        case MILExpressionKindIdentifier:
            __builtin_unreachable();
    }
    NSMutableArray<ANEGraphArgument *> *elements = [NSMutableArray array];
    for (MILExpressionSyntax *element in expression.elements) {
        ANEGraphArgument *imported = [self importExpression:element
            symbols:symbols diagnostics:diagnostics];
        if (!imported) return nil;
        [elements addObject:imported];
    }
    NSMutableArray<ANEGraphNamedArgument *> *arguments = [NSMutableArray array];
    for (MILArgumentSyntax *argument in expression.arguments) {
        ANEGraphArgument *imported = [self importExpression:argument.value
            symbols:symbols diagnostics:diagnostics];
        if (!imported) return nil;
        [arguments addObject:[[ANEGraphNamedArgument alloc]
            initWithName:argument.name value:imported]];
    }
    NSString *callee = expression.calleeName ?: expression.calleeType.name;
    ANEValueType *calleeValueType = expression.calleeType
        ? [self importType:expression.calleeType diagnostics:diagnostics
                    range:expression.range] : nil;
    if (expression.calleeType && !calleeValueType) return nil;
    return [[ANEGraphArgument alloc] initWithKind:kind text:expression.atom
        value:nil calleeName:callee calleeValueType:calleeValueType
        callArguments:arguments elements:elements
        range:expression.range];
}

+ (NSDictionary<NSString *, ANEGraphArgument *> *)
    importArguments:(NSArray<MILArgumentSyntax *> *)arguments
             symbols:(NSDictionary<NSString *, ANEGraphValue *> *)symbols
         diagnostics:(ANEDiagnosticEngine *)diagnostics
               range:(ANESourceRange)range {
    NSMutableDictionary *result = [NSMutableDictionary dictionary];
    for (MILArgumentSyntax *argument in arguments) {
        if (!argument.name) {
            [diagnostics emitSeverity:ANEDiagnosticSeverityError
                                code:@"mil.import.positional-operation-argument"
                             message:@"operation arguments must be named"
                               range:range];
            return nil;
        }
        if (result[argument.name]) {
            [diagnostics emitSeverity:ANEDiagnosticSeverityError
                                code:@"mil.import.duplicate-argument"
                             message:[NSString stringWithFormat:
                                @"duplicate argument '%@'", argument.name]
                               range:range];
            return nil;
        }
        ANEGraphArgument *value = [self importExpression:argument.value
            symbols:symbols diagnostics:diagnostics];
        if (!value) return nil;
        result[argument.name] = value;
    }
    return result;
}

+ (ANEGraphFunction *)importFunction:(MILFunctionSyntax *)function
                          diagnostics:(ANEDiagnosticEngine *)diagnostics {
    NSMutableDictionary<NSString *, ANEGraphValue *> *symbols =
        [NSMutableDictionary dictionary];
    NSMutableArray<ANEGraphValue *> *inputs = [NSMutableArray array];
    for (MILParameterSyntax *parameter in function.parameters) {
        if (symbols[parameter.name]) {
            [diagnostics emitSeverity:ANEDiagnosticSeverityError
                                code:@"mil.import.duplicate-value"
                             message:[NSString stringWithFormat:
                                @"duplicate SSA value '%@'", parameter.name]
                               range:function.range];
            return nil;
        }
        ANEValueType *type = [self importType:parameter.type
            diagnostics:diagnostics range:function.range];
        if (!type) return nil;
        ANEGraphValue *value = [[ANEGraphValue alloc]
            initWithName:parameter.name type:type];
        symbols[value.name] = value;
        [inputs addObject:value];
    }

    NSMutableArray<ANEGraphOperation *> *operations = [NSMutableArray array];
    for (MILOperationSyntax *operation in function.operations) {
        NSMutableSet<NSString *> *names = [NSMutableSet set];
        for (MILResultSyntax *result in operation.results) {
            if (symbols[result.name] || [names containsObject:result.name]) {
                [diagnostics emitSeverity:ANEDiagnosticSeverityError
                                    code:@"mil.import.duplicate-value"
                                 message:[NSString stringWithFormat:
                                    @"duplicate SSA value '%@'", result.name]
                                   range:operation.range];
                return nil;
            }
            [names addObject:result.name];
        }
        NSDictionary *arguments = [self importArguments:operation.arguments
            symbols:symbols diagnostics:diagnostics range:operation.range];
        NSDictionary *attributes = [self importArguments:operation.attributes
            symbols:symbols diagnostics:diagnostics range:operation.range];
        if (!arguments || !attributes) return nil;
        NSMutableArray<ANEGraphValue *> *results = [NSMutableArray array];
        for (MILResultSyntax *result in operation.results) {
            ANEValueType *type = [self importType:result.type
                diagnostics:diagnostics range:operation.range];
            if (!type) return nil;
            [results addObject:[[ANEGraphValue alloc]
                initWithName:result.name type:type]];
        }
        ANEGraphOperation *imported = [[ANEGraphOperation alloc]
            initWithOperationName:operation.operationName results:results
            arguments:arguments attributes:attributes range:operation.range];
        for (ANEGraphValue *result in results) symbols[result.name] = result;
        [operations addObject:imported];
    }

    NSMutableArray<ANEGraphValue *> *returns = [NSMutableArray array];
    for (NSString *name in function.returnNames) {
        ANEGraphValue *value = symbols[name];
        if (!value) {
            [diagnostics emitSeverity:ANEDiagnosticSeverityError
                                code:@"mil.import.unknown-return"
                             message:[NSString stringWithFormat:
                                @"unknown return value '%@'", name]
                               range:function.range];
            return nil;
        }
        [returns addObject:value];
    }
    return [[ANEGraphFunction alloc] initWithName:function.name
        opset:function.opset inputs:inputs operations:operations
        returnValues:returns];
}

/// Accepts only a plain decimal `int32(B)`: a value read wrongly would change
/// results without any error.
+ (BOOL)readBinaryPoint:(NSNumber *__autoreleasing *)binaryPoint
            fromProgram:(MILProgramSyntax *)program
            diagnostics:(ANEDiagnosticEngine *)diagnostics {
    *binaryPoint = nil;
    for (MILArgumentSyntax *attribute in program.attributes) {
        MILExpressionSyntax *call = attribute.value;
        // `[ANEBinaryPoint(int32(24))]` and `[ANEBinaryPoint]` have no name.
        NSString *name = attribute.name ?: call.calleeName ?:
            call.calleeType.name ?: call.atom;
        if (![name isEqualToString:kBinaryPoint]) continue;
        MILArgumentSyntax *argument = call.arguments.firstObject;
        const NSInteger value = binaryPointFromDigits(argument.value.atom);
        if (!attribute.name || *binaryPoint ||
            ![call.calleeName isEqualToString:@"int32"] ||
            call.arguments.count != 1 || argument.name ||
            argument.value.kind != MILExpressionKindInteger || value < 0) {
            [diagnostics emitSeverity:ANEDiagnosticSeverityError
                                code:@"mil.import.invalid-binary-point"
                             message:@"ANEBinaryPoint must be set once, as int32(B) with a decimal integer B from 4 to 31"
                               range:call.range];
            return NO;
        }
        *binaryPoint = @(value);
    }
    for (MILFunctionSyntax *function in program.functions)
        for (MILOperationSyntax *operation in function.operations)
            for (MILArgumentSyntax *argument in
                    [operation.arguments arrayByAddingObjectsFromArray:operation.attributes])
                if ([argument.name isEqualToString:kBinaryPoint]) {
                    [diagnostics emitSeverity:ANEDiagnosticSeverityError
                                        code:@"mil.import.invalid-binary-point"
                                     message:@"ANEBinaryPoint is a program attribute and cannot be set on one operation"
                                       range:operation.range];
                    return NO;
                }
    return YES;
}

+ (ANEGraphModule *)importProgram:(MILProgramSyntax *)program
                       diagnostics:(ANEDiagnosticEngine *)diagnostics {
    NSNumber *binaryPoint = nil;
    ANEGraphModule *module = [self importProgram:program
        binaryPoint:&binaryPoint diagnostics:diagnostics];
    if (!module || !binaryPoint) return module;
    [diagnostics emitSeverity:ANEDiagnosticSeverityError
                        code:@"mil.import.unsupported-binary-point"
                     message:@"this backend cannot encode ANEBinaryPoint; only H17 convolutions with fp16 weights can"
                       range:program.range];
    return nil;
}

+ (ANEGraphModule *)importProgram:(MILProgramSyntax *)program
                       binaryPoint:(NSNumber **)binaryPoint
                       diagnostics:(ANEDiagnosticEngine *)diagnostics {
    if (![self readBinaryPoint:binaryPoint fromProgram:program
                   diagnostics:diagnostics]) return nil;
    NSMutableArray<ANEGraphFunction *> *functions = [NSMutableArray array];
    for (MILFunctionSyntax *function in program.functions) {
        ANEGraphFunction *imported = [self importFunction:function
                                                  diagnostics:diagnostics];
        if (!imported) return nil;
        [functions addObject:imported];
    }
    return [[ANEGraphModule alloc] initWithVersion:program.version
                                        functions:functions];
}

@end
