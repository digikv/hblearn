/*
 * hblearn - machine learning basics for Harbour (like scikit-learn of Python)
 *
 *    o := HLTree():New( "class", 3 ):Fit( aRows, aLabels, { "AMOUNT", "DAYS" } )
 *    ? o:Predict( aNewRows )
 *    ? o:ToText()                    // the rules of the tree as text
 *
 * Models: HLLinear (least squares, ridge), HLLogistic (logistic regression),
 * HLTree (decision tree, classes or values), HLForest (random forest),
 * HLKMeans (groups), HLPCA (principal components), HLScaler (standardize).
 * Every model: :Fit( X, y [, aCols ] ), :Predict( X ), :Score( X, y ).
 * X: array of rows, hbnumpy matrix, or an hbframe table (aCols = the columns).
 *
 * Copyright 2026 Srdjan Dragojlovic
 * License: GPL 2 or later with the Harbour exception (see LICENSE.txt)
 */

#include "hbclass.ch"

#define HL_EPS   0.000000001

/* ---------------------------------------------------------------- scaler */

CREATE CLASS HLScaler

   VAR aMean      INIT {}
   VAR aStd       INIT {}
   VAR aFeatures  INIT {}

   METHOD Fit( X, aCols )
   METHOD Transform( X )
   METHOD FitTransform( X, aCols )   INLINE ::Fit( X, aCols ):Transform( X )
   METHOD Inverse( X )

ENDCLASS

METHOD Fit( X, aCols ) CLASS HLScaler

   LOCAL aNames, aX := _HL_X( X, aCols, @aNames ), n := Len( aX ), d, i, j, v

   _HL_NotEmpty( aX )
   d := Len( aX[ 1 ] )
   ::aFeatures := aNames
   ::aMean := _HL_ColMeans( aX )
   ::aStd := AFill( Array( d ), 0 )
   FOR i := 1 TO n
      FOR j := 1 TO d
         v := aX[ i ][ j ] - ::aMean[ j ]
         ::aStd[ j ] += v * v
      NEXT
   NEXT
   FOR j := 1 TO d
      ::aStd[ j ] := Sqrt( ::aStd[ j ] / n )      /* population std, as scikit-learn */
      IF ::aStd[ j ] < HL_EPS
         ::aStd[ j ] := 1
      ENDIF
   NEXT

   RETURN Self

METHOD Transform( X ) CLASS HLScaler

   LOCAL aX := _HL_X( X, ::aFeatures ), i, j

   FOR i := 1 TO Len( aX )
      FOR j := 1 TO Len( aX[ i ] )
         aX[ i ][ j ] := ( aX[ i ][ j ] - ::aMean[ j ] ) / ::aStd[ j ]
      NEXT
   NEXT

   RETURN aX

METHOD Inverse( X ) CLASS HLScaler

   LOCAL aX := _HL_X( X ), i, j

   FOR i := 1 TO Len( aX )
      FOR j := 1 TO Len( aX[ i ] )
         aX[ i ][ j ] := aX[ i ][ j ] * ::aStd[ j ] + ::aMean[ j ]
      NEXT
   NEXT

   RETURN aX

/* ---------------------------------------------------------------- linear regression */

CREATE CLASS HLLinear

   VAR nAlpha     INIT 0        // ridge penalty, 0 = ordinary least squares
   VAR aCoef      INIT {}
   VAR nIntercept INIT 0
   VAR aFeatures  INIT {}

   METHOD New( nAlpha )
   METHOD Fit( X, y, aCols )
   METHOD Predict( X )
   METHOD Score( X, y )         INLINE HL_R2( _HL_Y( y ), ::Predict( X ) )

ENDCLASS

METHOD New( nAlpha ) CLASS HLLinear

   ::nAlpha := hb_defaultValue( nAlpha, 0 )

   RETURN Self

METHOD Fit( X, y, aCols ) CLASS HLLinear

   LOCAL aNames, aX := _HL_X( X, aCols, @aNames ), aY := _HL_Y( y ), n, d, aM, nYm := 0, aA, aB, i, j, pA, pT, w

   _HL_Check( aX, aY )
   n := Len( aX )
   d := Len( aX[ 1 ] )
   ::aFeatures := aNames
   aM := _HL_ColMeans( aX )
   AEval( aY, {| v | nYm += v } )
   nYm /= n
   /* centered data: the intercept is not penalized */
   aA := Array( n )
   aB := Array( n )
   FOR i := 1 TO n
      aA[ i ] := Array( d )
      FOR j := 1 TO d
         aA[ i ][ j ] := aX[ i ][ j ] - aM[ j ]
      NEXT
      aB[ i ] := aY[ i ] - nYm
   NEXT
   pA := nd_FromArray( aA )
   IF ::nAlpha > 0
      pT := nd_Transpose( pA )
      w := nd_ToArray( nd_Solve( nd_Add( nd_MatMul( pT, pA ), nd_Mul( nd_Eye( d ), ::nAlpha ) ), ;
                                 nd_MatMul( pT, nd_FromArray( aB ) ) ) )
   ELSE
      w := nd_ToArray( nd_LstSq( pA, nd_FromArray( aB ) ) )
   ENDIF
   ::aCoef := _HL_Flat( w )
   ::nIntercept := nYm
   FOR j := 1 TO d
      ::nIntercept -= ::aCoef[ j ] * aM[ j ]
   NEXT

   RETURN Self

METHOD Predict( X ) CLASS HLLinear

   LOCAL aX := _HL_X( X, ::aFeatures ), a := Array( Len( aX ) ), i, j, v

   FOR i := 1 TO Len( aX )
      v := ::nIntercept
      FOR j := 1 TO Len( ::aCoef )
         v += ::aCoef[ j ] * aX[ i ][ j ]
      NEXT
      a[ i ] := v
   NEXT

   RETURN a

/* ---------------------------------------------------------------- logistic regression */

CREATE CLASS HLLogistic

   VAR nC         INIT 1        // inverse of the L2 penalty, as scikit-learn
   VAR nMaxIter   INIT 100
   VAR aClasses   INIT {}
   VAR aCoef      INIT {}       // per model { intercept, w1, ..., wd }; 2 classes: one model
   VAR aFeatures  INIT {}

   METHOD New( nC )
   METHOD Fit( X, y, aCols )
   METHOD PredictProba( X )
   METHOD Predict( X )
   METHOD Score( X, y )         INLINE HL_Accuracy( _HL_Y( y ), ::Predict( X ) )

ENDCLASS

METHOD New( nC ) CLASS HLLogistic

   ::nC := hb_defaultValue( nC, 1 )

   RETURN Self

METHOD Fit( X, y, aCols ) CLASS HLLogistic

   LOCAL aNames, aX := _HL_X( X, aCols, @aNames ), aY := _HL_Y( y ), aT, k, i, nK, cX

   _HL_Check( aX, aY )
   ::aFeatures := aNames
   ::aClasses := _HL_Classes( aY )
   nK := Len( ::aClasses )
   IF nK < 2
      _HL_Error( "only one class in y" )
   ENDIF
   ::aCoef := {}
   cX := HL_C_MATRIX( aX, Len( aX[ 1 ] ) )
   FOR k := iif( nK == 2, 2, 1 ) TO nK          /* one against the rest */
      aT := Array( Len( aY ) )
      FOR i := 1 TO Len( aY )
         aT[ i ] := iif( _HL_Same( aY[ i ], ::aClasses[ k ] ), 1, 0 )
      NEXT
      AAdd( ::aCoef, _HL_LogFit( cX, Len( aX ), Len( aX[ 1 ] ), aT, 1 / ::nC, ::nMaxIter ) )
   NEXT

   RETURN Self

/* rows of probabilities, one column per class of aClasses */
METHOD PredictProba( X ) CLASS HLLogistic

   LOCAL aX := _HL_X( X, ::aFeatures ), aP := Array( Len( aX ) ), i, k, p, nSum, aR

   FOR i := 1 TO Len( aX )
      IF Len( ::aClasses ) == 2
         p := _HL_Sigmoid( _HL_Dot1( ::aCoef[ 1 ], aX[ i ] ) )
         aP[ i ] := { 1 - p, p }
      ELSE
         aR := Array( Len( ::aCoef ) )
         nSum := 0
         FOR k := 1 TO Len( ::aCoef )
            aR[ k ] := _HL_Sigmoid( _HL_Dot1( ::aCoef[ k ], aX[ i ] ) )
            nSum += aR[ k ]
         NEXT
         FOR k := 1 TO Len( aR )
            aR[ k ] /= nSum
         NEXT
         aP[ i ] := aR
      ENDIF
   NEXT

   RETURN aP

METHOD Predict( X ) CLASS HLLogistic

   LOCAL aP := ::PredictProba( X ), a := Array( Len( aP ) ), i

   FOR i := 1 TO Len( aP )
      a[ i ] := ::aClasses[ _HL_ArgMax( aP[ i ] ) ]
   NEXT

   RETURN a

/* Newton (IRLS) for one 0/1 target; the intercept is not penalized */
STATIC FUNCTION _HL_LogFit( cX, n, nF, aT, nLambda, nMaxIter )

   LOCAL d := nF + 1, w := AFill( Array( nF + 1 ), 0 ), r, aG, aH, j, aD, nIt, nMax

   FOR nIt := 1 TO nMaxIter
      r := HL_C_LOGGH( cX, n, nF, aT, w )         /* gradient and Hessian, in C */
      aG := r[ 1 ]
      aH := r[ 2 ]
      FOR j := 2 TO d
         aG[ j ] += nLambda * w[ j ]
         aH[ j ][ j ] += nLambda
      NEXT
      aD := _HL_Flat( nd_ToArray( nd_Solve( nd_FromArray( aH ), nd_FromArray( aG ) ) ) )
      nMax := 0
      FOR j := 1 TO d
         w[ j ] -= aD[ j ]
         nMax := Max( nMax, Abs( aD[ j ] ) )
      NEXT
      IF nMax < HL_EPS
         EXIT
      ENDIF
   NEXT

   RETURN w

STATIC FUNCTION _HL_Sigmoid( z )

   IF z >= 0
      RETURN 1 / ( 1 + Exp( -Min( z, 700 ) ) )
   ENDIF
   z := Exp( Max( z, -700 ) )

   RETURN z / ( 1 + z )

/* w[ 1 ] + w[ 2.. ] . x */
STATIC FUNCTION _HL_Dot1( w, x )

   LOCAL v := w[ 1 ], j

   FOR j := 1 TO Len( x )
      v += w[ j + 1 ] * x[ j ]
   NEXT

   RETURN v

/* ---------------------------------------------------------------- k-means */

CREATE CLASS HLKMeans

   VAR nK         INIT 3
   VAR nInit      INIT 10       // runs from different starts, the best is kept
   VAR nMaxIter   INIT 300
   VAR nSeed      INIT 1
   VAR nTol       INIT 0.0001   // stop when the centers move less (relative to the variance)
   VAR aCenters   INIT {}
   VAR aLabels    INIT {}       // group of each row, 1..nK
   VAR nInertia                 // sum of squared distances to the centers
   VAR nIter      INIT 0
   VAR aFeatures  INIT {}

   METHOD New( nK, nSeed )
   METHOD Fit( X, aCols )
   METHOD Predict( X )
   METHOD FitPredict( X, aCols )    INLINE ::Fit( X, aCols ):aLabels

ENDCLASS

METHOD New( nK, nSeed ) CLASS HLKMeans

   ::nK := hb_defaultValue( nK, 3 )
   ::nSeed := hb_defaultValue( nSeed, 1 )

   RETURN Self

METHOD Fit( X, aCols ) CLASS HLKMeans

   LOCAL aNames, aX := _HL_X( X, aCols, @aNames ), r

   _HL_NotEmpty( aX )
   IF ::nK > Len( aX )
      _HL_Error( "more groups than rows" )
   ENDIF
   ::aFeatures := aNames
   r := HL_C_KMEANS( HL_C_MATRIX( aX, Len( aX[ 1 ] ) ), Len( aX ), Len( aX[ 1 ] ), ::nK, ::nInit, ::nMaxIter, ::nSeed, ::nTol )
   ::aCenters := r[ 1 ]
   ::aLabels := r[ 2 ]
   ::nInertia := r[ 3 ]
   ::nIter := r[ 4 ]

   RETURN Self

METHOD Predict( X ) CLASS HLKMeans

   LOCAL aX := _HL_X( X, ::aFeatures ), a := Array( Len( aX ) ), i, nD

   FOR i := 1 TO Len( aX )
      a[ i ] := _HL_Nearest( aX[ i ], ::aCenters, @nD )
   NEXT

   RETURN a

STATIC FUNCTION _HL_Nearest( x, aC, nBest )

   LOCAL k, nD, nK := 1

   nBest := NIL
   FOR k := 1 TO Len( aC )
      nD := _HL_Dist2( x, aC[ k ] )
      IF nBest == NIL .OR. nD < nBest
         nBest := nD
         nK := k
      ENDIF
   NEXT

   RETURN nK

STATIC FUNCTION _HL_Dist2( a, b )

   LOCAL v := 0, j, t

   FOR j := 1 TO Len( a )
      t := a[ j ] - b[ j ]
      v += t * t
   NEXT

   RETURN v

/* ---------------------------------------------------------------- PCA */

CREATE CLASS HLPCA

   VAR nComponents              // NIL = all
   VAR aMean      INIT {}
   VAR aComponents INIT {}      // one row per component, length = number of features
   VAR aVariance  INIT {}       // variance explained by each component
   VAR aRatio     INIT {}       // the same as a part of the total (0..1)
   VAR aFeatures  INIT {}

   METHOD New( nComponents )
   METHOD Fit( X, aCols )
   METHOD Transform( X )
   METHOD FitTransform( X, aCols )  INLINE ::Fit( X, aCols ):Transform( X )
   METHOD Inverse( aZ )

ENDCLASS

METHOD New( nComponents ) CLASS HLPCA

   ::nComponents := nComponents

   RETURN Self

METHOD Fit( X, aCols ) CLASS HLPCA

   LOCAL aNames, aX := _HL_X( X, aCols, @aNames ), n, d, aA, i, j, r, aS, aVt, nTot := 0, nK, nBig, nSign

   _HL_NotEmpty( aX )
   n := Len( aX )
   d := Len( aX[ 1 ] )
   IF n < 2
      _HL_Error( "too few rows" )
   ENDIF
   ::aFeatures := aNames
   ::aMean := _HL_ColMeans( aX )
   aA := Array( n )
   FOR i := 1 TO n
      aA[ i ] := Array( d )
      FOR j := 1 TO d
         aA[ i ][ j ] := aX[ i ][ j ] - ::aMean[ j ]
      NEXT
   NEXT
   r := nd_SVD( nd_FromArray( aA ) )
   aS := _HL_Flat( nd_ToArray( r[ 2 ] ) )
   aVt := nd_ToArray( r[ 3 ] )
   IF d == 1 .AND. ! HB_ISARRAY( aVt[ 1 ] )
      aVt := { aVt }
   ENDIF
   AEval( aS, {| v | nTot += v * v } )
   nK := Min( hb_defaultValue( ::nComponents, Len( aS ) ), Len( aS ) )
   ::aComponents := {}
   ::aVariance := {}
   ::aRatio := {}
   FOR i := 1 TO nK
      /* sign: the largest weight positive, so the result does not depend on the method */
      nBig := 1
      FOR j := 2 TO d
         IF Abs( aVt[ i ][ j ] ) > Abs( aVt[ i ][ nBig ] ) + HL_EPS
            nBig := j
         ENDIF
      NEXT
      nSign := iif( aVt[ i ][ nBig ] < 0, -1, 1 )
      AAdd( ::aComponents, Array( d ) )
      FOR j := 1 TO d
         ::aComponents[ i ][ j ] := nSign * aVt[ i ][ j ]
      NEXT
      AAdd( ::aVariance, aS[ i ] ^ 2 / ( n - 1 ) )
      AAdd( ::aRatio, iif( nTot > 0, aS[ i ] ^ 2 / nTot, 0 ) )
   NEXT

   RETURN Self

METHOD Transform( X ) CLASS HLPCA

   LOCAL aX := _HL_X( X, ::aFeatures ), aZ := Array( Len( aX ) ), i, j, k, v

   FOR i := 1 TO Len( aX )
      aZ[ i ] := Array( Len( ::aComponents ) )
      FOR k := 1 TO Len( ::aComponents )
         v := 0
         FOR j := 1 TO Len( ::aMean )
            v += ( aX[ i ][ j ] - ::aMean[ j ] ) * ::aComponents[ k ][ j ]
         NEXT
         aZ[ i ][ k ] := v
      NEXT
   NEXT

   RETURN aZ

METHOD Inverse( aZ ) CLASS HLPCA

   LOCAL aX := Array( Len( aZ ) ), i, j, k

   FOR i := 1 TO Len( aZ )
      aX[ i ] := AClone( ::aMean )
      FOR k := 1 TO Len( ::aComponents )
         FOR j := 1 TO Len( ::aMean )
            aX[ i ][ j ] += aZ[ i ][ k ] * ::aComponents[ k ][ j ]
         NEXT
      NEXT
   NEXT

   RETURN aX

/* ---------------------------------------------------------------- decision tree */

CREATE CLASS HLTree

   VAR cTask      INIT "class"  // "class": classes (Gini), "reg": numbers (squared error)
   VAR nMaxDepth                // NIL = no limit
   VAR nMinSplit  INIT 2        // a node with fewer rows is not split
   VAR nMinLeaf   INIT 1        // rows at least in a leaf
   VAR xMaxFeatures             // features tried per split: NIL all, a number, "sqrt"
   VAR nSeed      INIT 1
   VAR aNodes     INIT {}       // { nFeature, nThreshold, nLeft, nRight, xValue, aCounts, nRows, nImpurity }
   VAR aClasses   INIT {}
   VAR aFeatures  INIT {}
   VAR aImportance INIT {}      // share of each feature in the decrease of impurity (sum 1)

   METHOD New( cTask, nMaxDepth, nMinLeaf )
   METHOD Fit( X, y, aCols )
   METHOD FitMatrix( cX, n, d, aYc, lBoot, cOrder )   // internal: data prepared by HL_C_MATRIX()
   METHOD Predict( X )
   METHOD PredictProba( X )
   METHOD Score( X, y )
   METHOD ToText( nDecimals )
   METHOD Depth()
   METHOD Leaves()

ENDCLASS

METHOD New( cTask, nMaxDepth, nMinLeaf ) CLASS HLTree

   ::cTask := iif( HB_ISSTRING( cTask ) .AND. Lower( Left( cTask, 3 ) ) == "reg", "reg", "class" )
   ::nMaxDepth := nMaxDepth
   ::nMinLeaf := hb_defaultValue( nMinLeaf, 1 )

   RETURN Self

METHOD Fit( X, y, aCols ) CLASS HLTree

   LOCAL aNames, aX := _HL_X( X, aCols, @aNames ), aY := _HL_Y( y ), n, d, i, aYc

   _HL_Check( aX, aY )
   n := Len( aX )
   d := Len( aX[ 1 ] )
   ::aFeatures := aNames
   IF ::cTask == "class"
      ::aClasses := _HL_Classes( aY )
      aYc := Array( n )
      FOR i := 1 TO n
         aYc[ i ] := hb_AScan( ::aClasses, aY[ i ],,, .T. )
      NEXT
   ELSE
      ::aClasses := {}
      aYc := aY
      FOR i := 1 TO n
         IF ! HB_ISNUMERIC( aYc[ i ] )
            _HL_Error( "y must be numbers for a regression tree" )
         ENDIF
      NEXT
   ENDIF

   RETURN ::FitMatrix( HL_C_MATRIX( aX, d ), n, d, aYc, .F. )

/* the tree is grown in C (hlcore.c); lBoot: rows drawn with return (forest) */
METHOD FitMatrix( cX, n, d, aYc, lBoot, cOrder ) CLASS HLTree

   LOCAL r, nTot := 0, f

   r := HL_C_TREE( cX, n, d, aYc, ::cTask == "class", Len( ::aClasses ), ::nMaxDepth, ::nMinSplit, ::nMinLeaf, ;
                   _HL_MaxF( ::xMaxFeatures, d ), ::nSeed, lBoot, cOrder )
   ::aNodes := r[ 1 ]
   ::aImportance := r[ 2 ]
   AEval( ::aImportance, {| v | nTot += v } )
   IF nTot > 0
      FOR f := 1 TO d
         ::aImportance[ f ] /= nTot
      NEXT
   ENDIF

   RETURN Self

METHOD Predict( X ) CLASS HLTree

   LOCAL aL := _HL_Leaves( Self, _HL_X( X, ::aFeatures ) ), a := Array( Len( aL ) ), i

   FOR i := 1 TO Len( aL )
      a[ i ] := iif( ::cTask == "class", ::aClasses[ ::aNodes[ aL[ i ] ][ 5 ] ], ::aNodes[ aL[ i ] ][ 5 ] )
   NEXT

   RETURN a

METHOD PredictProba( X ) CLASS HLTree

   LOCAL aL, a, i, k, aN

   IF !( ::cTask == "class" )
      _HL_Error( "PredictProba() is for classes" )
   ENDIF
   aL := _HL_Leaves( Self, _HL_X( X, ::aFeatures ) )
   a := Array( Len( aL ) )
   FOR i := 1 TO Len( aL )
      aN := ::aNodes[ aL[ i ] ]
      a[ i ] := Array( Len( ::aClasses ) )
      FOR k := 1 TO Len( ::aClasses )
         a[ i ][ k ] := aN[ 6 ][ k ] / aN[ 7 ]
      NEXT
   NEXT

   RETURN a

METHOD Score( X, y ) CLASS HLTree

   IF ::cTask == "class"
      RETURN HL_Accuracy( _HL_Y( y ), ::Predict( X ) )
   ENDIF

   RETURN HL_R2( _HL_Y( y ), ::Predict( X ) )

/* the rules as text, like export_text() of scikit-learn */
METHOD ToText( nDecimals ) CLASS HLTree

   LOCAL cOut := ""

   IF ! Empty( ::aNodes )
      _HL_TreeText( Self, 1, 0, @cOut, hb_defaultValue( nDecimals, 2 ) )
   ENDIF

   RETURN cOut

METHOD Depth() CLASS HLTree
   RETURN iif( Empty( ::aNodes ), 0, _HL_NodeDepth( ::aNodes, 1 ) )

METHOD Leaves() CLASS HLTree

   LOCAL n := 0

   AEval( ::aNodes, {| a | iif( a[ 1 ] == 0, n++, NIL ) } )

   RETURN n

STATIC FUNCTION _HL_NodeDepth( aNodes, nNode )

   IF aNodes[ nNode ][ 1 ] == 0
      RETURN 0
   ENDIF

   RETURN 1 + Max( _HL_NodeDepth( aNodes, aNodes[ nNode ][ 3 ] ), _HL_NodeDepth( aNodes, aNodes[ nNode ][ 4 ] ) )

/* the leaf of every row (in C): rows aX, or the matrix string cX */
STATIC FUNCTION _HL_Leaves( o, aX, cX )

   IF cX == NIL
      IF Empty( aX )
         RETURN {}
      ENDIF
      cX := HL_C_MATRIX( aX, Len( o:aFeatures ) )
   ENDIF

   RETURN HL_C_LEAVES( o:aNodes, cX, Int( hb_BLen( cX ) / ( 8 * Len( o:aFeatures ) ) ), Len( o:aFeatures ) )

STATIC PROCEDURE _HL_TreeText( o, nNode, nLevel, cOut, nDec )

   LOCAL aN := o:aNodes[ nNode ], cInd := Replicate( "|   ", nLevel ) + "|--- ", cName, cThr

   IF aN[ 1 ] == 0
      IF o:cTask == "class"
         cOut += cInd + "class: " + hb_CStr( o:aClasses[ aN[ 5 ] ] ) + "  (" + hb_ntos( aN[ 6 ][ aN[ 5 ] ] ) + " of " + hb_ntos( aN[ 7 ] ) + ")" + hb_eol()
      ELSE
         cOut += cInd + "value: " + hb_ntos( Round( aN[ 5 ], nDec ) ) + "  (" + hb_ntos( aN[ 7 ] ) + " rows)" + hb_eol()
      ENDIF
      RETURN
   ENDIF
   cName := o:aFeatures[ aN[ 1 ] ]
   cThr := hb_ntos( Round( aN[ 2 ], nDec ) )
   cOut += cInd + cName + " <= " + cThr + hb_eol()
   _HL_TreeText( o, aN[ 3 ], nLevel + 1, @cOut, nDec )
   cOut += cInd + cName + " >  " + cThr + hb_eol()
   _HL_TreeText( o, aN[ 4 ], nLevel + 1, @cOut, nDec )

   RETURN

STATIC FUNCTION _HL_MaxF( x, d )

   IF HB_ISSTRING( x ) .AND. Lower( x ) == "sqrt"
      RETURN Max( 1, Int( Sqrt( d ) ) )
   ELSEIF HB_ISNUMERIC( x ) .AND. x > 0 .AND. x < 1
      RETURN Max( 1, Int( x * d ) )
   ELSEIF HB_ISNUMERIC( x ) .AND. x >= 1
      RETURN Min( d, Int( x ) )
   ENDIF

   RETURN d

/* ---------------------------------------------------------------- random forest */

CREATE CLASS HLForest

   VAR cTask      INIT "class"
   VAR nTrees     INIT 100
   VAR nMaxDepth
   VAR nMinLeaf   INIT 1
   VAR xMaxFeatures             // NIL: "sqrt" for classes, all for numbers (as scikit-learn)
   VAR nSeed      INIT 1
   VAR aTrees     INIT {}
   VAR aClasses   INIT {}
   VAR aFeatures  INIT {}
   VAR aImportance INIT {}

   METHOD New( cTask, nTrees, nMaxDepth )
   METHOD Fit( X, y, aCols )
   METHOD Predict( X )
   METHOD PredictProba( X )
   METHOD Score( X, y )

ENDCLASS

METHOD New( cTask, nTrees, nMaxDepth ) CLASS HLForest

   ::cTask := iif( HB_ISSTRING( cTask ) .AND. Lower( Left( cTask, 3 ) ) == "reg", "reg", "class" )
   ::nTrees := hb_defaultValue( nTrees, 100 )
   ::nMaxDepth := nMaxDepth

   RETURN Self

METHOD Fit( X, y, aCols ) CLASS HLForest

   LOCAL aNames, aX := _HL_X( X, aCols, @aNames ), aY := _HL_Y( y ), aR := _HL_Rng( ::nSeed ), n, d, t, i, o, f, cX, aYc, cOrder

   _HL_Check( aX, aY )
   n := Len( aX )
   d := Len( aX[ 1 ] )
   ::aFeatures := aNames
   IF ::cTask == "class"
      ::aClasses := _HL_Classes( aY )
      aYc := Array( n )
      FOR i := 1 TO n
         aYc[ i ] := hb_AScan( ::aClasses, aY[ i ],,, .T. )
      NEXT
   ELSE
      ::aClasses := {}
      aYc := aY
   ENDIF
   cX := HL_C_MATRIX( aX, d )
   cOrder := HL_C_ORDER( cX, n, d )             /* sorted once for all the trees */
   ::aTrees := {}
   ::aImportance := AFill( Array( d ), 0 )
   FOR t := 1 TO ::nTrees
      o := HLTree():New( ::cTask, ::nMaxDepth, ::nMinLeaf )
      o:xMaxFeatures := iif( ::xMaxFeatures == NIL, iif( ::cTask == "class", "sqrt", NIL ), ::xMaxFeatures )
      o:nSeed := _HL_RandInt( aR, 2147483646 )
      o:aFeatures := aNames
      o:aClasses := ::aClasses
      o:FitMatrix( cX, n, d, aYc, .T., cOrder )  /* each tree on rows drawn with return */
      FOR f := 1 TO d
         ::aImportance[ f ] += o:aImportance[ f ] / ::nTrees
      NEXT
      AAdd( ::aTrees, o )
   NEXT

   RETURN Self

METHOD PredictProba( X ) CLASS HLForest

   LOCAL aX := _HL_X( X, ::aFeatures )

   IF !( ::cTask == "class" )
      _HL_Error( "PredictProba() is for classes" )
   ENDIF

   RETURN _HL_ForestRun( Self, aX, Len( ::aClasses ) )

METHOD Predict( X ) CLASS HLForest

   LOCAL aX := _HL_X( X, ::aFeatures ), aP, a, i

   IF ::cTask == "class"
      aP := _HL_ForestRun( Self, aX, Len( ::aClasses ) )
      a := Array( Len( aP ) )
      FOR i := 1 TO Len( aP )
         a[ i ] := ::aClasses[ _HL_ArgMax( aP[ i ] ) ]
      NEXT
      RETURN a
   ENDIF

   RETURN _HL_ForestRun( Self, aX, 0 )

/* all the trees at once, in C */
STATIC FUNCTION _HL_ForestRun( o, aX, nK )

   LOCAL aN := {}, t

   IF Empty( aX )
      RETURN {}
   ENDIF
   FOR EACH t IN o:aTrees
      AAdd( aN, t:aNodes )
   NEXT

   RETURN HL_C_FOREST( aN, HL_C_MATRIX( aX, Len( o:aFeatures ) ), Len( aX ), Len( o:aFeatures ), nK )

METHOD Score( X, y ) CLASS HLForest

   IF ::cTask == "class"
      RETURN HL_Accuracy( _HL_Y( y ), ::Predict( X ) )
   ENDIF

   RETURN HL_R2( _HL_Y( y ), ::Predict( X ) )

/* ---------------------------------------------------------------- metrics */

FUNCTION HL_Accuracy( aTrue, aPred )

   LOCAL i, n := 0

   FOR i := 1 TO Len( aTrue )
      IF _HL_Same( aTrue[ i ], aPred[ i ] )
         n++
      ENDIF
   NEXT

   RETURN iif( Empty( aTrue ), 0, n / Len( aTrue ) )

/* { aClasses, aMatrix }: aMatrix[ true class ][ predicted class ] */
FUNCTION HL_Confusion( aTrue, aPred )

   LOCAL aC := _HL_Classes( _HL_Join( aTrue, aPred ) ), aM := Array( Len( aC ) ), i

   FOR i := 1 TO Len( aC )
      aM[ i ] := AFill( Array( Len( aC ) ), 0 )
   NEXT
   FOR i := 1 TO Len( aTrue )
      aM[ hb_AScan( aC, aTrue[ i ],,, .T. ) ][ hb_AScan( aC, aPred[ i ],,, .T. ) ]++
   NEXT

   RETURN { aC, aM }

/* precision, recall, F1 and count of each class, as text (classification_report) */
FUNCTION HL_Report( aTrue, aPred, nDec )

   LOCAL r := HL_Confusion( aTrue, aPred ), aC := r[ 1 ], aM := r[ 2 ], k, i, nTP, nP, nT, nPrec, nRec, nF1, cOut, nW := 9

   nDec := hb_defaultValue( nDec, 2 )
   AEval( aC, {| x | nW := Max( nW, Len( hb_CStr( x ) ) ) } )
   cOut := PadR( "", nW ) + "  precision     recall         f1    support" + hb_eol()
   FOR k := 1 TO Len( aC )
      nTP := aM[ k ][ k ]
      nP := 0
      nT := 0
      FOR i := 1 TO Len( aC )
         nP += aM[ i ][ k ]
         nT += aM[ k ][ i ]
      NEXT
      nPrec := iif( nP > 0, nTP / nP, 0 )
      nRec := iif( nT > 0, nTP / nT, 0 )
      nF1 := iif( nPrec + nRec > 0, 2 * nPrec * nRec / ( nPrec + nRec ), 0 )
      cOut += PadR( hb_CStr( aC[ k ] ), nW ) + Str( nPrec, 11, nDec ) + Str( nRec, 11, nDec ) + Str( nF1, 11, nDec ) + Str( nT, 11 ) + hb_eol()
   NEXT
   cOut += PadR( "accuracy", nW ) + Space( 22 ) + Str( HL_Accuracy( aTrue, aPred ), 11, nDec ) + Str( Len( aTrue ), 11 ) + hb_eol()

   RETURN cOut

/* coefficient of determination: 1 = perfect, 0 = as good as the mean */
FUNCTION HL_R2( aTrue, aPred )

   LOCAL nM := 0, nRes := 0, nTot := 0, i

   AEval( aTrue, {| v | nM += v } )
   nM /= Len( aTrue )
   FOR i := 1 TO Len( aTrue )
      nRes += ( aTrue[ i ] - aPred[ i ] ) ^ 2
      nTot += ( aTrue[ i ] - nM ) ^ 2
   NEXT

   RETURN iif( nTot > 0, 1 - nRes / nTot, iif( nRes > 0, 0, 1 ) )

FUNCTION HL_MAE( aTrue, aPred )

   LOCAL n := 0, i

   FOR i := 1 TO Len( aTrue )
      n += Abs( aTrue[ i ] - aPred[ i ] )
   NEXT

   RETURN n / Len( aTrue )

FUNCTION HL_RMSE( aTrue, aPred )

   LOCAL n := 0, i

   FOR i := 1 TO Len( aTrue )
      n += ( aTrue[ i ] - aPred[ i ] ) ^ 2
   NEXT

   RETURN Sqrt( n / Len( aTrue ) )

/* silhouette of groups: -1..1, higher = better separated (to choose the number of groups) */
FUNCTION HL_Silhouette( X, aLabels, aCols )

   LOCAL aX := _HL_X( X, aCols ), aG := _HL_Classes( aLabels ), aIdx := Array( Len( aLabels ) ), i

   _HL_Check( aX, aLabels )
   FOR i := 1 TO Len( aLabels )
      aIdx[ i ] := hb_AScan( aG, aLabels[ i ],,, .T. )
   NEXT

   RETURN HL_C_SILHOUETTE( HL_C_MATRIX( aX, Len( aX[ 1 ] ) ), Len( aX ), Len( aX[ 1 ] ), aIdx, Len( aG ) )

/* ---------------------------------------------------------------- data */

/* { Xtrain, Xtest, ytrain, ytest }; nTest: a part (0.25) or a number of rows.
   hbframe tables stay tables, the rest become arrays of rows */
FUNCTION HL_TrainTestSplit( X, y, nTest, nSeed )

   LOCAL lFrame := _HL_IsFrame( X ), aX, aY := iif( y == NIL, NIL, _HL_Y( y ) ), n, aP, aTr := {}, aTe := {}, i, aR := _HL_Rng( hb_defaultValue( nSeed, 1 ) )

   aX := iif( lFrame, NIL, _HL_X( X ) )
   n := iif( lFrame, X:Rows(), Len( aX ) )
   nTest := hb_defaultValue( nTest, 0.25 )
   IF nTest < 1
      nTest := Int( nTest * n + 0.999999 )
   ENDIF
   aP := _HL_Perm( aR, n )
   FOR i := 1 TO n
      AAdd( iif( i <= nTest, aTe, aTr ), aP[ i ] )
   NEXT

   RETURN { iif( lFrame, X:Take( aTr ), _HL_Pick( aX, aTr ) ), iif( lFrame, X:Take( aTe ), _HL_Pick( aX, aTe ) ), ;
            iif( aY == NIL, NIL, _HL_Pick( aY, aTr ) ), iif( aY == NIL, NIL, _HL_Pick( aY, aTe ) ) }

/* k-fold cross validation: the score of each fold; bModel makes a new model */
FUNCTION HL_CrossVal( bModel, X, y, nFolds, nSeed, aCols )

   LOCAL aNames, aX := _HL_X( X, aCols, @aNames ), aY := _HL_Y( y ), n := Len( aX ), aP, aScores := {}, f, i, aTr, aTe, o

   nFolds := hb_defaultValue( nFolds, 5 )
   aP := _HL_Perm( _HL_Rng( hb_defaultValue( nSeed, 1 ) ), n )
   FOR f := 1 TO nFolds
      aTr := {}
      aTe := {}
      FOR i := 1 TO n
         AAdd( iif( ( i - 1 ) % nFolds + 1 == f, aTe, aTr ), aP[ i ] )
      NEXT
      o := Eval( bModel )
      o:Fit( _HL_Pick( aX, aTr ), _HL_Pick( aY, aTr ), aNames )
      AAdd( aScores, o:Score( _HL_Pick( aX, aTe ), _HL_Pick( aY, aTe ) ) )
   NEXT

   RETURN aScores

/* one column of 0 / 1 per distinct value: { aNames, aRows } */
FUNCTION HL_OneHot( aValues, cPrefix )

   LOCAL aC := _HL_Classes( aValues ), aNames := {}, aRows := Array( Len( aValues ) ), i, x

   cPrefix := hb_defaultValue( cPrefix, "" )
   FOR EACH x IN aC
      AAdd( aNames, cPrefix + hb_CStr( x ) )
   NEXT
   FOR i := 1 TO Len( aValues )
      aRows[ i ] := AFill( Array( Len( aC ) ), 0 )
      aRows[ i ][ hb_AScan( aC, aValues[ i ],,, .T. ) ] := 1
   NEXT

   RETURN { aNames, aRows }

/* ---------------------------------------------------------------- helpers */

STATIC FUNCTION _HL_IsFrame( X )
   RETURN HB_ISOBJECT( X ) .AND. __objHasMsg( X, "TOSERIES" ) .AND. __objHasMsg( X, "TAKE" )

/* rows of numbers from an array, hbnumpy matrix or hbframe table;
   aNames gets the names of the features */
STATIC FUNCTION _HL_X( X, aCols, aNames )

   LOCAL aRows, aC := {}, n, i, j, d, xv, c, lOk

   IF _HL_IsFrame( X )
      IF HB_ISSTRING( aCols )
         aCols := { aCols }
      ENDIF
      IF Empty( aCols )
         aCols := {}
         FOR EACH c IN X:Names()
            lOk := .T.
            FOR EACH xv IN X:Col( c )
               IF !( HB_ISNUMERIC( xv ) .OR. HB_ISLOGICAL( xv ) )
                  lOk := .F.
                  EXIT
               ENDIF
            NEXT
            IF lOk
               AAdd( aCols, c )
            ENDIF
         NEXT
      ENDIF
      FOR EACH c IN aCols
         AAdd( aC, X:Col( c ) )
      NEXT
      n := X:Rows()
      aRows := Array( n )
      FOR i := 1 TO n
         aRows[ i ] := Array( Len( aC ) )
         FOR j := 1 TO Len( aC )
            aRows[ i ][ j ] := _HL_Num( aC[ j ][ i ], aCols[ j ] )
         NEXT
      NEXT
      aNames := AClone( aCols )
      RETURN aRows
   ENDIF

   IF HB_ISOBJECT( X ) .AND. __objHasMsg( X, "PND" )
      X := X:pND
   ENDIF
   IF HB_ISPOINTER( X )
      X := nd_ToArray( X )
   ENDIF
   IF ! HB_ISARRAY( X )
      _HL_Error( "X must be an array of rows, an hbnumpy matrix or an hbframe table" )
   ENDIF
   aRows := Array( Len( X ) )
   d := NIL
   FOR i := 1 TO Len( X )
      xv := X[ i ]
      IF HB_ISARRAY( xv )
         aRows[ i ] := Array( Len( xv ) )
         FOR j := 1 TO Len( xv )
            aRows[ i ][ j ] := _HL_Num( xv[ j ], j )
         NEXT
      ELSE
         aRows[ i ] := { _HL_Num( xv, 1 ) }
      ENDIF
      IF d == NIL
         d := Len( aRows[ i ] )
      ELSEIF Len( aRows[ i ] ) != d
         _HL_Error( "row " + hb_ntos( i ) + " has " + hb_ntos( Len( aRows[ i ] ) ) + " values, the first " + hb_ntos( d ) )
      ENDIF
   NEXT
   d := hb_defaultValue( d, 0 )
   IF HB_ISARRAY( aCols ) .AND. Len( aCols ) == d
      aNames := AClone( aCols )
   ELSE
      aNames := Array( d )
      FOR j := 1 TO d
         aNames[ j ] := "x" + hb_ntos( j )
      NEXT
   ENDIF

   RETURN aRows

STATIC FUNCTION _HL_Num( x, xCol )

   IF HB_ISNUMERIC( x )
      RETURN x
   ELSEIF HB_ISLOGICAL( x )
      RETURN iif( x, 1, 0 )
   ENDIF
   _HL_Error( "not a number in column " + hb_CStr( xCol ) + ": " + hb_ValToExp( x ) + ;
              iif( HB_ISSTRING( x ), " (texts: HL_OneHot())", "" ) )

   RETURN 0

STATIC FUNCTION _HL_Y( y )

   IF HB_ISOBJECT( y ) .AND. __objHasMsg( y, "PND" )
      y := y:pND
   ENDIF
   IF HB_ISPOINTER( y )
      RETURN _HL_Flat( nd_ToArray( y ) )
   ENDIF
   IF ! HB_ISARRAY( y )
      _HL_Error( "y must be an array" )
   ENDIF

   RETURN y

STATIC PROCEDURE _HL_Check( aX, aY )

   _HL_NotEmpty( aX )
   IF Len( aX ) != Len( aY )
      _HL_Error( hb_ntos( Len( aX ) ) + " rows of X, " + hb_ntos( Len( aY ) ) + " values of y" )
   ENDIF

   RETURN

STATIC PROCEDURE _HL_NotEmpty( aX )

   IF Empty( aX ) .OR. Empty( aX[ 1 ] )
      _HL_Error( "no data" )
   ENDIF

   RETURN

/* sorted distinct values */
STATIC FUNCTION _HL_Classes( aY )

   LOCAL a := ASort( AClone( aY ) ), aC := {}, x

   FOR EACH x IN a
      IF Empty( aC ) .OR. ! _HL_Same( ATail( aC ), x )
         AAdd( aC, x )
      ENDIF
   NEXT

   RETURN aC

STATIC FUNCTION _HL_Same( a, b )
   RETURN ValType( a ) == ValType( b ) .AND. a == b

STATIC FUNCTION _HL_Join( a, b )

   LOCAL c := AClone( a ), x

   FOR EACH x IN b
      AAdd( c, x )
   NEXT

   RETURN c

STATIC FUNCTION _HL_ColMeans( aX )

   LOCAL d := Len( aX[ 1 ] ), aM := AFill( Array( d ), 0 ), i, j

   FOR i := 1 TO Len( aX )
      FOR j := 1 TO d
         aM[ j ] += aX[ i ][ j ]
      NEXT
   NEXT
   FOR j := 1 TO d
      aM[ j ] /= Len( aX )
   NEXT

   RETURN aM

/* { { a }, { b } } -> { a, b } (results of hbnumpy may be n x 1) */
STATIC FUNCTION _HL_Flat( a )

   LOCAL b, x

   IF ! Empty( a ) .AND. HB_ISARRAY( a[ 1 ] )
      b := {}
      FOR EACH x IN a
         AAdd( b, x[ 1 ] )
      NEXT
      RETURN b
   ENDIF

   RETURN a

STATIC FUNCTION _HL_ArgMax( a )

   LOCAL k, n := 1

   FOR k := 2 TO Len( a )
      IF a[ k ] > a[ n ]
         n := k
      ENDIF
   NEXT

   RETURN n

STATIC FUNCTION _HL_Pick( a, aIdx )

   LOCAL b := Array( Len( aIdx ) ), i

   FOR i := 1 TO Len( aIdx )
      b[ i ] := a[ aIdx[ i ] ]
   NEXT

   RETURN b

/* own random numbers (Park-Miller): the same results on every platform and Harbour */
STATIC FUNCTION _HL_Rng( nSeed )
   RETURN { Int( Abs( hb_defaultValue( nSeed, 1 ) ) ) % 2147483646 + 1 }

STATIC FUNCTION _HL_Rand( aR )

   aR[ 1 ] := ( aR[ 1 ] * 48271 ) % 2147483647

   RETURN aR[ 1 ] / 2147483647

STATIC FUNCTION _HL_RandInt( aR, n )
   RETURN Min( n, Int( _HL_Rand( aR ) * n ) + 1 )

STATIC FUNCTION _HL_Perm( aR, n )

   LOCAL a := Array( n ), i, j, t

   FOR i := 1 TO n
      a[ i ] := i
   NEXT
   FOR i := n TO 2 STEP -1
      j := _HL_RandInt( aR, i )
      t := a[ i ]
      a[ i ] := a[ j ]
      a[ j ] := t
   NEXT

   RETURN a

STATIC PROCEDURE _HL_Error( cText )

   LOCAL oErr := ErrorNew()

   oErr:severity := 2
   oErr:genCode := 1
   oErr:subSystem := "HBLEARN"
   oErr:subCode := 1
   oErr:description := cText
   oErr:canDefault := .F.
   Eval( ErrorBlock(), oErr )

   RETURN
