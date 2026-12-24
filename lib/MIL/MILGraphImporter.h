#import <Foundation/Foundation.h>

#import "ANEDiagnostic.h"
#import "ANEGraphIR.h"
#import "MILSyntax.h"

NS_ASSUME_NONNULL_BEGIN

@interface MILGraphImporter : NSObject
/// Imports for a backend without an accumulator binary-point encoding: a
/// program that sets `ANEBinaryPoint` is an error, never a silent default.
+ (nullable ANEGraphModule *)importProgram:(MILProgramSyntax *)program
                               diagnostics:(ANEDiagnosticEngine *)diagnostics;
/// Imports and hands over the program attribute `ANEBinaryPoint = int32(B)`,
/// B in 4...31, or nil when it is absent. The caller must encode or refuse it.
+ (nullable ANEGraphModule *)importProgram:(MILProgramSyntax *)program
                               binaryPoint:(NSNumber *_Nullable *_Nonnull)binaryPoint
                               diagnostics:(ANEDiagnosticEngine *)diagnostics;
@end

NS_ASSUME_NONNULL_END

