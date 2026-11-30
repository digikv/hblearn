/*
 * hblearn - the loops that must be fast: tree growing, k-means, silhouette,
 * the logistic gradient, walking the trees
 *
 * Copyright 2026 Srdjan Dragojlovic
 * License: GPL 2 or later with the Harbour exception (see LICENSE.txt)
 */

#include "hbapi.h"
#include "hbapiitm.h"
#include "hbapierr.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define HL_EPS   0.000000001

/* the same random numbers as _HL_Rand() of hblearn.prg (Park-Miller) */
static double hl_rnd( HB_I64 * s )
{
   *s = ( *s * 48271 ) % 2147483647;
   return ( double ) *s / 2147483647.0;
}

/* 0 .. n-1 */
static HB_ISIZ hl_rndint( HB_I64 * s, HB_ISIZ n )
{
   HB_ISIZ k = ( HB_ISIZ ) ( hl_rnd( s ) * ( double ) n );
   return k >= n ? n - 1 : k;
}

static HB_I64 hl_seed( double nSeed )
{
   HB_I64 s = ( HB_I64 ) fabs( nSeed );
   return s % 2147483646 + 1;
}

static void * hl_alloc( HB_SIZE n )
{
   void * p = hb_xgrab( n ? n : 1 );
   memset( p, 0, n ? n : 1 );
   return p;
}

/* HL_C_MATRIX( aRows, nCols ) --> string of n * d doubles, row after row */
HB_FUNC( HL_C_MATRIX )
{
   PHB_ITEM pA = hb_param( 1, HB_IT_ARRAY );
   HB_SIZE n = pA ? hb_arrayLen( pA ) : 0, d = ( HB_SIZE ) hb_parns( 2 ), i, j, nLen = n * d * sizeof( double );
   double * p = ( double * ) hb_xgrab( nLen + 1 );

   for( i = 0; i < n; i++ )
   {
      PHB_ITEM pR = hb_arrayGetItemPtr( pA, i + 1 );
      for( j = 0; j < d; j++ )
         p[ i * d + j ] = hb_arrayGetND( pR, j + 1 );
   }
   ( ( char * ) p )[ nLen ] = 0;
   hb_retclen_buffer( ( char * ) p, nLen );
}

static double * hl_vector( PHB_ITEM pA, HB_SIZE n )
{
   double * p = ( double * ) hl_alloc( n * sizeof( double ) );
   HB_SIZE i;

   for( i = 0; i < n && pA && i < hb_arrayLen( pA ); i++ )
      p[ i ] = hb_arrayGetND( pA, i + 1 );
   return p;
}

/* ------------------------------------------------------------ tree */

typedef struct
{
   int      f;          /* feature 0.., -1 leaf */
   double   thr;
   int      left, right;
   double   val;        /* class 1.. or mean */
   double * cnt;        /* counts of the classes */
   int      n;
   double   imp;
} HLNODE;

typedef struct
{
   const double * X;
   int      d, K, lClass;
   double * y;          /* per sample */
   int *    rows;       /* sample -> row of X */
   int **   S;          /* per feature: samples sorted by it */
   int *    tmp;
   char *   flag;
   int *    feat;
   double * aL;
   int      maxDepth, minSplit, minLeaf, maxF;
   HB_I64   seed;
   double * imp;
   HLNODE * nodes;
   int      nNodes, nAlloc;
} HLTREE;

#define HL_XV( t, s, f )   ( ( t )->X[ ( HB_SIZE ) ( t )->rows[ s ] * ( t )->d + ( f ) ] )

static int hl_addnode( HLTREE * t, double val, double * cnt, int n, double imp )
{
   HLNODE * p;

   if( t->nNodes == t->nAlloc )
   {
      t->nAlloc = t->nAlloc ? t->nAlloc * 2 : 64;
      t->nodes = ( HLNODE * ) hb_xrealloc( t->nodes, t->nAlloc * sizeof( HLNODE ) );
   }
   p = &t->nodes[ t->nNodes ];
   p->f = -1;
   p->thr = 0;
   p->left = p->right = -1;
   p->val = val;
   p->cnt = cnt;
   p->n = n;
   p->imp = imp;
   return t->nNodes++;
}

static int hl_grow( HLTREE * t, int lo, int hi, int depth )
{
   int n = hi - lo, d = t->d, K = t->K, i, j, k, f, ff, nf, node, bestF = -1, bestJ = 0, cc, nL, nR, child;
   double sum = 0, sq = 0, imp, val, best = 0, thr = 0, sqL, sqR, sumL, r, v, v1, v2, cost;
   double * cnt = NULL;
   int * s0 = t->S[ 0 ];

   if( t->lClass )
   {
      cnt = ( double * ) hl_alloc( K * sizeof( double ) );
      for( i = lo; i < hi; i++ )
         cnt[ ( int ) t->y[ s0[ i ] ] - 1 ] += 1;
      k = 0;
      for( i = 0; i < K; i++ )
      {
         sq += cnt[ i ] * cnt[ i ];
         if( cnt[ i ] > cnt[ k ] )
            k = i;
      }
      imp = 1 - sq / ( ( double ) n * n );
      val = k + 1;
   }
   else
   {
      for( i = lo; i < hi; i++ )
      {
         v = t->y[ s0[ i ] ];
         sum += v;
         sq += v * v;
      }
      val = sum / n;
      imp = sq / n - val * val;
      if( imp < 0 )
         imp = 0;
   }
   node = hl_addnode( t, val, cnt, n, imp );
   if( n < t->minSplit || n < 2 * t->minLeaf || imp <= HL_EPS || ( t->maxDepth >= 0 && depth >= t->maxDepth ) )
      return node;

   for( f = 0; f < d; f++ )
      t->feat[ f ] = f;
   nf = d;
   if( t->maxF < d )                       /* random features (forest) */
   {
      for( f = 0; f < t->maxF; f++ )
      {
         j = f + ( int ) hl_rndint( &t->seed, d - f );
         k = t->feat[ f ];
         t->feat[ f ] = t->feat[ j ];
         t->feat[ j ] = k;
      }
      nf = t->maxF;
   }

   for( ff = 0; ff < nf; ff++ )
   {
      int * s;
      f = t->feat[ ff ];
      s = t->S[ f ];
      if( t->lClass )
      {
         memset( t->aL, 0, K * sizeof( double ) );
         sqL = 0;
         sqR = sq;
         for( j = 1; j < n; j++ )          /* j rows on the left */
         {
            cc = ( int ) t->y[ s[ lo + j - 1 ] ] - 1;
            t->aL[ cc ] += 1;
            sqL += 2 * t->aL[ cc ] - 1;
            r = cnt[ cc ] - t->aL[ cc ];
            sqR -= 2 * r + 1;
            if( j < t->minLeaf || n - j < t->minLeaf )
               continue;
            v1 = HL_XV( t, s[ lo + j - 1 ], f );
            v2 = HL_XV( t, s[ lo + j ], f );
            if( v2 - v1 <= HL_EPS * ( fabs( v1 ) > 1 ? fabs( v1 ) : 1 ) )
               continue;
            nL = j;
            nR = n - j;
            cost = nL - sqL / nL + nR - sqR / nR;
            if( bestF < 0 || cost < best - HL_EPS )
            {
               best = cost;
               bestF = f;
               bestJ = j;
               thr = ( v1 + v2 ) / 2;
               if( thr >= v2 )
                  thr = v1;
            }
         }
      }
      else
      {
         sumL = 0;
         sqL = 0;
         for( j = 1; j < n; j++ )
         {
            v = t->y[ s[ lo + j - 1 ] ];
            sumL += v;
            sqL += v * v;
            if( j < t->minLeaf || n - j < t->minLeaf )
               continue;
            v1 = HL_XV( t, s[ lo + j - 1 ], f );
            v2 = HL_XV( t, s[ lo + j ], f );
            if( v2 - v1 <= HL_EPS * ( fabs( v1 ) > 1 ? fabs( v1 ) : 1 ) )
               continue;
            nL = j;
            nR = n - j;
            cost = ( sqL - sumL * sumL / nL ) + ( ( sq - sqL ) - ( sum - sumL ) * ( sum - sumL ) / nR );
            if( bestF < 0 || cost < best - HL_EPS * ( fabs( best ) > 1 ? fabs( best ) : 1 ) )
            {
               best = cost;
               bestF = f;
               bestJ = j;
               thr = ( v1 + v2 ) / 2;
               if( thr >= v2 )
                  thr = v1;
            }
         }
      }
   }
   if( bestF < 0 )
      return node;

   v = n * imp - best;
   t->imp[ bestF ] += v > 0 ? v : 0;
   {
      int * sb = t->S[ bestF ];
      for( j = 0; j < n; j++ )
         t->flag[ sb[ lo + j ] ] = ( char ) ( j < bestJ );
   }
   for( f = 0; f < d; f++ )                /* the same split in every sorted list, order kept */
   {
      int * s = t->S[ f ], a = lo, b = 0;
      for( i = lo; i < hi; i++ )
      {
         if( t->flag[ s[ i ] ] )
            s[ a++ ] = s[ i ];
         else
            t->tmp[ b++ ] = s[ i ];
      }
      memcpy( s + a, t->tmp, b * sizeof( int ) );
   }
   t->nodes[ node ].f = bestF;
   t->nodes[ node ].thr = thr;
   child = hl_grow( t, lo, lo + bestJ, depth + 1 );
   t->nodes[ node ].left = child;
   child = hl_grow( t, lo + bestJ, hi, depth + 1 );
   t->nodes[ node ].right = child;
   return node;
}

typedef struct
{
   double v;
   int    p;
} HLSORT;

static int hl_cmp( const void * a, const void * b )
{
   const HLSORT * x = ( const HLSORT * ) a, * y = ( const HLSORT * ) b;
   if( x->v < y->v )
      return -1;
   if( x->v > y->v )
      return 1;
   return x->p < y->p ? -1 : ( x->p > y->p ? 1 : 0 );
}

/* HL_C_ORDER( cX, n, d ) --> string of d * n ints: the rows sorted by each feature
   (made once for a forest, so that every tree only rearranges it) */
HB_FUNC( HL_C_ORDER )
{
   const double * X = ( const double * ) hb_parc( 1 );
   int n = hb_parni( 2 ), d = hb_parni( 3 ), f, i;
   HB_SIZE nLen = ( HB_SIZE ) n * d * sizeof( int );
   int * o;
   HLSORT * srt;

   if( n < 1 || d < 1 || ( HB_SIZE ) n * d * sizeof( double ) > hb_parclen( 1 ) )
   {
      hb_retc_null();
      return;
   }
   o = ( int * ) hb_xgrab( nLen + 1 );
   srt = ( HLSORT * ) hl_alloc( n * sizeof( HLSORT ) );
   for( f = 0; f < d; f++ )
   {
      for( i = 0; i < n; i++ )
      {
         srt[ i ].v = X[ ( HB_SIZE ) i * d + f ];
         srt[ i ].p = i;
      }
      qsort( srt, n, sizeof( HLSORT ), hl_cmp );
      for( i = 0; i < n; i++ )
         o[ ( HB_SIZE ) f * n + i ] = srt[ i ].p;
   }
   hb_xfree( srt );
   ( ( char * ) o )[ nLen ] = 0;
   hb_retclen_buffer( ( char * ) o, nLen );
}

/* HL_C_TREE( cX, n, d, aY, lClass, nK, nMaxDepth|NIL, nMinSplit, nMinLeaf, nMaxF, nSeed, lBootstrap [, cOrder ] )
   --> { aNodes, aImportance }; node: { nFeature, nThr, nLeft, nRight, xValue, aCounts|NIL, nRows, nImpurity } */
HB_FUNC( HL_C_TREE )
{
   HLTREE t;
   int n = hb_parni( 2 ), d = hb_parni( 3 ), i, f, k;
   double * yAll = hl_vector( hb_param( 4, HB_IT_ARRAY ), n );
   HLSORT * srt;
   PHB_ITEM pRet, pNodes, pImp;

   if( ( HB_SIZE ) n * d * sizeof( double ) > hb_parclen( 1 ) || n < 1 || d < 1 )
   {
      hb_xfree( yAll );
      hb_errRT_BASE( EG_ARG, 3012, "HL_C_TREE: wrong matrix", HB_ERR_FUNCNAME, HB_ERR_ARGS_BASEPARAMS );
      return;
   }
   memset( &t, 0, sizeof( t ) );
   t.X = ( const double * ) hb_parc( 1 );
   t.d = d;
   t.lClass = hb_parl( 5 );
   t.K = t.lClass ? hb_parni( 6 ) : 0;
   t.maxDepth = HB_ISNUM( 7 ) ? hb_parni( 7 ) : -1;
   t.minSplit = hb_parni( 8 ) < 2 ? 2 : hb_parni( 8 );
   t.minLeaf = hb_parni( 9 ) < 1 ? 1 : hb_parni( 9 );
   t.maxF = hb_parni( 10 ) < 1 || hb_parni( 10 ) > d ? d : hb_parni( 10 );
   t.seed = hl_seed( hb_parnd( 11 ) );
   t.rows = ( int * ) hl_alloc( n * sizeof( int ) );
   t.y = ( double * ) hl_alloc( n * sizeof( double ) );
   for( i = 0; i < n; i++ )
   {
      t.rows[ i ] = hb_parl( 12 ) ? ( int ) hl_rndint( &t.seed, n ) : i;
      t.y[ i ] = yAll[ t.rows[ i ] ];
   }
   hb_xfree( yAll );
   t.S = ( int ** ) hl_alloc( d * sizeof( int * ) );
   if( hb_parclen( 13 ) >= ( HB_SIZE ) n * d * sizeof( int ) )
   {
      /* samples in the order of the rows sorted once: linear, no sorting */
      const int * ord = ( const int * ) hb_parc( 13 );
      int * head = ( int * ) hl_alloc( n * sizeof( int ) ), * next = ( int * ) hl_alloc( n * sizeof( int ) ), kk, q;
      for( i = 0; i < n; i++ )
         head[ i ] = -1;
      for( i = n - 1; i >= 0; i-- )        /* samples of each row, in increasing order */
      {
         next[ i ] = head[ t.rows[ i ] ];
         head[ t.rows[ i ] ] = i;
      }
      for( f = 0; f < d; f++ )
      {
         t.S[ f ] = ( int * ) hl_alloc( n * sizeof( int ) );
         kk = 0;
         for( i = 0; i < n; i++ )
            for( q = head[ ord[ ( HB_SIZE ) f * n + i ] ]; q >= 0; q = next[ q ] )
               t.S[ f ][ kk++ ] = q;
      }
      hb_xfree( head );
      hb_xfree( next );
   }
   else
   {
      srt = ( HLSORT * ) hl_alloc( n * sizeof( HLSORT ) );
      for( f = 0; f < d; f++ )
      {
         for( i = 0; i < n; i++ )
         {
            srt[ i ].v = HL_XV( &t, i, f );
            srt[ i ].p = i;
         }
         qsort( srt, n, sizeof( HLSORT ), hl_cmp );
         t.S[ f ] = ( int * ) hl_alloc( n * sizeof( int ) );
         for( i = 0; i < n; i++ )
            t.S[ f ][ i ] = srt[ i ].p;
      }
      hb_xfree( srt );
   }
   t.tmp = ( int * ) hl_alloc( n * sizeof( int ) );
   t.flag = ( char * ) hl_alloc( n );
   t.feat = ( int * ) hl_alloc( d * sizeof( int ) );
   t.aL = ( double * ) hl_alloc( ( t.K + 1 ) * sizeof( double ) );
   t.imp = ( double * ) hl_alloc( d * sizeof( double ) );

   hl_grow( &t, 0, n, 0 );

   pRet = hb_itemArrayNew( 2 );
   pNodes = hb_arrayGetItemPtr( pRet, 1 );
   hb_arrayNew( pNodes, t.nNodes );
   for( i = 0; i < t.nNodes; i++ )
   {
      HLNODE * p = &t.nodes[ i ];
      PHB_ITEM pN = hb_arrayGetItemPtr( pNodes, i + 1 );
      hb_arrayNew( pN, 8 );
      hb_arraySetNI( pN, 1, p->f + 1 );
      hb_arraySetND( pN, 2, p->thr );
      hb_arraySetNI( pN, 3, p->left + 1 );
      hb_arraySetNI( pN, 4, p->right + 1 );
      if( t.lClass )
      {
         PHB_ITEM pC = hb_arrayGetItemPtr( pN, 6 );
         hb_arraySetNI( pN, 5, ( int ) p->val );
         hb_arrayNew( pC, t.K );
         for( k = 0; k < t.K; k++ )
            hb_arraySetNI( pC, k + 1, ( int ) p->cnt[ k ] );
         hb_xfree( p->cnt );
      }
      else
         hb_arraySetND( pN, 5, p->val );
      hb_arraySetNI( pN, 7, p->n );
      hb_arraySetND( pN, 8, p->imp );
   }
   pImp = hb_arrayGetItemPtr( pRet, 2 );
   hb_arrayNew( pImp, d );
   for( f = 0; f < d; f++ )
      hb_arraySetND( pImp, f + 1, t.imp[ f ] );
   hb_itemReturnRelease( pRet );

   for( f = 0; f < d; f++ )
      hb_xfree( t.S[ f ] );
   hb_xfree( t.S );
   hb_xfree( t.rows );
   hb_xfree( t.y );
   hb_xfree( t.tmp );
   hb_xfree( t.flag );
   hb_xfree( t.feat );
   hb_xfree( t.aL );
   hb_xfree( t.imp );
   if( t.nodes )
      hb_xfree( t.nodes );
}

/* HL_C_LEAVES( aNodes, cX, n, d ) --> the leaf (node number) of each row */
HB_FUNC( HL_C_LEAVES )
{
   PHB_ITEM pNodes = hb_param( 1, HB_IT_ARRAY );
   HB_SIZE nN = pNodes ? hb_arrayLen( pNodes ) : 0, i;
   int n = hb_parni( 3 ), d = hb_parni( 4 ), r;
   const double * X = ( const double * ) hb_parc( 2 );
   int * fe, * le, * ri;
   double * th;
   PHB_ITEM pRet;

   if( nN == 0 || ( HB_SIZE ) n * d * sizeof( double ) > hb_parclen( 2 ) )
   {
      hb_reta( 0 );
      return;
   }
   fe = ( int * ) hl_alloc( nN * sizeof( int ) );
   le = ( int * ) hl_alloc( nN * sizeof( int ) );
   ri = ( int * ) hl_alloc( nN * sizeof( int ) );
   th = ( double * ) hl_alloc( nN * sizeof( double ) );
   for( i = 0; i < nN; i++ )
   {
      PHB_ITEM pN = hb_arrayGetItemPtr( pNodes, i + 1 );
      fe[ i ] = hb_arrayGetNI( pN, 1 );
      th[ i ] = hb_arrayGetND( pN, 2 );
      le[ i ] = hb_arrayGetNI( pN, 3 );
      ri[ i ] = hb_arrayGetNI( pN, 4 );
   }
   pRet = hb_itemArrayNew( n );
   for( r = 0; r < n; r++ )
   {
      int k = 1;
      while( fe[ k - 1 ] > 0 && fe[ k - 1 ] <= d )
         k = X[ ( HB_SIZE ) r * d + fe[ k - 1 ] - 1 ] <= th[ k - 1 ] ? le[ k - 1 ] : ri[ k - 1 ];
      hb_arraySetNI( pRet, r + 1, k );
   }
   hb_itemReturnRelease( pRet );
   hb_xfree( fe );
   hb_xfree( le );
   hb_xfree( ri );
   hb_xfree( th );
}

/* HL_C_FOREST( aTrees (aNodes of each), cX, n, d, nK ) --> nK > 0: rows of mean class
   probabilities; nK 0: the mean value of each row */
HB_FUNC( HL_C_FOREST )
{
   PHB_ITEM pTrees = hb_param( 1, HB_IT_ARRAY );
   const double * X = ( const double * ) hb_parc( 2 );
   int n = hb_parni( 3 ), d = hb_parni( 4 ), K = hb_parni( 5 ), nT = pTrees ? ( int ) hb_arrayLen( pTrees ) : 0, t, r, k;
   double * acc;
   PHB_ITEM pRet;

   if( n < 1 || nT < 1 || ( HB_SIZE ) n * d * sizeof( double ) > hb_parclen( 2 ) )
   {
      hb_reta( 0 );
      return;
   }
   acc = ( double * ) hl_alloc( ( HB_SIZE ) n * ( K > 0 ? K : 1 ) * sizeof( double ) );
   for( t = 0; t < nT; t++ )
   {
      PHB_ITEM pNodes = hb_arrayGetItemPtr( pTrees, t + 1 );
      HB_SIZE nN = hb_arrayLen( pNodes ), i;
      int * fe = ( int * ) hl_alloc( nN * sizeof( int ) ), * le = ( int * ) hl_alloc( nN * sizeof( int ) ), * ri = ( int * ) hl_alloc( nN * sizeof( int ) );
      double * th = ( double * ) hl_alloc( nN * sizeof( double ) ), * val = ( double * ) hl_alloc( nN * ( K > 0 ? K : 1 ) * sizeof( double ) );
      for( i = 0; i < nN; i++ )
      {
         PHB_ITEM pN = hb_arrayGetItemPtr( pNodes, i + 1 );
         fe[ i ] = hb_arrayGetNI( pN, 1 );
         th[ i ] = hb_arrayGetND( pN, 2 );
         le[ i ] = hb_arrayGetNI( pN, 3 );
         ri[ i ] = hb_arrayGetNI( pN, 4 );
         if( fe[ i ] == 0 )                  /* leaf */
         {
            if( K > 0 )
            {
               PHB_ITEM pC = hb_arrayGetItemPtr( pN, 6 );
               double nR = hb_arrayGetND( pN, 7 );
               for( k = 0; k < K; k++ )
                  val[ i * K + k ] = nR > 0 ? hb_arrayGetND( pC, k + 1 ) / nR : 0;
            }
            else
               val[ i ] = hb_arrayGetND( pN, 5 );
         }
      }
      for( r = 0; r < n; r++ )
      {
         int q = 1;
         while( nN > 0 && fe[ q - 1 ] > 0 && fe[ q - 1 ] <= d )
            q = X[ ( HB_SIZE ) r * d + fe[ q - 1 ] - 1 ] <= th[ q - 1 ] ? le[ q - 1 ] : ri[ q - 1 ];
         if( K > 0 )
            for( k = 0; k < K; k++ )
               acc[ ( HB_SIZE ) r * K + k ] += val[ ( HB_SIZE ) ( q - 1 ) * K + k ];
         else
            acc[ r ] += val[ q - 1 ];
      }
      hb_xfree( fe );
      hb_xfree( le );
      hb_xfree( ri );
      hb_xfree( th );
      hb_xfree( val );
   }
   pRet = hb_itemArrayNew( n );
   for( r = 0; r < n; r++ )
   {
      if( K > 0 )
      {
         PHB_ITEM pR = hb_arrayGetItemPtr( pRet, r + 1 );
         hb_arrayNew( pR, K );
         for( k = 0; k < K; k++ )
            hb_arraySetND( pR, k + 1, acc[ ( HB_SIZE ) r * K + k ] / nT );
      }
      else
         hb_arraySetND( pRet, r + 1, acc[ r ] / nT );
   }
   hb_itemReturnRelease( pRet );
   hb_xfree( acc );
}

/* ------------------------------------------------------------ k-means */

static double hl_dist2( const double * a, const double * b, int d )
{
   double v = 0, t;
   int j;
   for( j = 0; j < d; j++ )
   {
      t = a[ j ] - b[ j ];
      v += t * t;
   }
   return v;
}

static int hl_nearest( const double * x, const double * C, int k, int d, double * pD )
{
   int c, best = 0;
   double bd = -1, t;
   for( c = 0; c < k; c++ )
   {
      t = hl_dist2( x, C + ( HB_SIZE ) c * d, d );
      if( bd < 0 || t < bd )
      {
         bd = t;
         best = c;
      }
   }
   *pD = bd;
   return best;
}

/* HL_C_KMEANS( cX, n, d, k, nInit, nMaxIter, nSeed, nTol ) --> { aCenters, aLabels, nInertia, nIter } */
HB_FUNC( HL_C_KMEANS )
{
   const double * X = ( const double * ) hb_parc( 1 );
   int n = hb_parni( 2 ), d = hb_parni( 3 ), k = hb_parni( 4 ), nInit = hb_parni( 5 ), maxIt = hb_parni( 6 );
   double tol = hb_parnd( 8 ), tolAbs = 0, inertia, bestIn = -1, sum, u, nd, shift;
   HB_I64 seed = hl_seed( hb_parnd( 7 ) );
   double * C, * Cold, * D, * bestC, * mean;
   int * lab, * bestLab, * cnt, run, i, j, c, it, bestIt = 0, changed;
   PHB_ITEM pRet, pC, pL;

   if( n < 1 || d < 1 || k < 1 || k > n || ( HB_SIZE ) n * d * sizeof( double ) > hb_parclen( 1 ) )
   {
      hb_errRT_BASE( EG_ARG, 3012, "HL_C_KMEANS: wrong arguments", HB_ERR_FUNCNAME, HB_ERR_ARGS_BASEPARAMS );
      return;
   }
   C = ( double * ) hl_alloc( ( HB_SIZE ) k * d * sizeof( double ) );
   Cold = ( double * ) hl_alloc( ( HB_SIZE ) k * d * sizeof( double ) );
   bestC = ( double * ) hl_alloc( ( HB_SIZE ) k * d * sizeof( double ) );
   D = ( double * ) hl_alloc( n * sizeof( double ) );
   lab = ( int * ) hl_alloc( n * sizeof( int ) );
   bestLab = ( int * ) hl_alloc( n * sizeof( int ) );
   cnt = ( int * ) hl_alloc( k * sizeof( int ) );
   mean = ( double * ) hl_alloc( d * sizeof( double ) );

   /* tolerance relative to the variance of the data, as scikit-learn */
   for( i = 0; i < n; i++ )
      for( j = 0; j < d; j++ )
         mean[ j ] += X[ ( HB_SIZE ) i * d + j ] / n;
   for( i = 0; i < n; i++ )
      for( j = 0; j < d; j++ )
         tolAbs += ( X[ ( HB_SIZE ) i * d + j ] - mean[ j ] ) * ( X[ ( HB_SIZE ) i * d + j ] - mean[ j ] ) / n;
   tolAbs = tol * tolAbs / d;

   for( run = 0; run < ( nInit < 1 ? 1 : nInit ); run++ )
   {
      /* k-means++ */
      i = ( int ) hl_rndint( &seed, n );
      memcpy( C, X + ( HB_SIZE ) i * d, d * sizeof( double ) );
      for( i = 0; i < n; i++ )
         D[ i ] = hl_dist2( X + ( HB_SIZE ) i * d, C, d );
      for( c = 1; c < k; c++ )
      {
         sum = 0;
         for( i = 0; i < n; i++ )
            sum += D[ i ];
         if( sum <= 0 )
            j = ( int ) hl_rndint( &seed, n );
         else
         {
            u = hl_rnd( &seed ) * sum;
            for( j = 0; j < n - 1; j++ )
            {
               u -= D[ j ];
               if( u <= 0 )
                  break;
            }
         }
         memcpy( C + ( HB_SIZE ) c * d, X + ( HB_SIZE ) j * d, d * sizeof( double ) );
         for( i = 0; i < n; i++ )
         {
            nd = hl_dist2( X + ( HB_SIZE ) i * d, C + ( HB_SIZE ) c * d, d );
            if( nd < D[ i ] )
               D[ i ] = nd;
         }
      }
      /* Lloyd */
      for( i = 0; i < n; i++ )
         lab[ i ] = -1;
      for( it = 1; it <= maxIt; it++ )
      {
         changed = 0;
         for( i = 0; i < n; i++ )
         {
            c = hl_nearest( X + ( HB_SIZE ) i * d, C, k, d, &D[ i ] );
            if( lab[ i ] != c )
            {
               lab[ i ] = c;
               changed = 1;
            }
         }
         if( ! changed )
            break;
         memcpy( Cold, C, ( HB_SIZE ) k * d * sizeof( double ) );
         memset( C, 0, ( HB_SIZE ) k * d * sizeof( double ) );
         memset( cnt, 0, k * sizeof( int ) );
         for( i = 0; i < n; i++ )
         {
            cnt[ lab[ i ] ]++;
            for( j = 0; j < d; j++ )
               C[ ( HB_SIZE ) lab[ i ] * d + j ] += X[ ( HB_SIZE ) i * d + j ];
         }
         for( c = 0; c < k; c++ )
         {
            if( cnt[ c ] == 0 )              /* an empty group takes the farthest row */
            {
               int far = 0;
               for( i = 1; i < n; i++ )
                  if( D[ i ] > D[ far ] )
                     far = i;
               memcpy( C + ( HB_SIZE ) c * d, X + ( HB_SIZE ) far * d, d * sizeof( double ) );
               D[ far ] = 0;
            }
            else
               for( j = 0; j < d; j++ )
                  C[ ( HB_SIZE ) c * d + j ] /= cnt[ c ];
         }
         shift = 0;
         for( i = 0; i < k * d; i++ )
            shift += ( C[ i ] - Cold[ i ] ) * ( C[ i ] - Cold[ i ] );
         if( shift <= tolAbs )
            break;
      }
      inertia = 0;
      for( i = 0; i < n; i++ )
      {
         lab[ i ] = hl_nearest( X + ( HB_SIZE ) i * d, C, k, d, &nd );
         inertia += nd;
      }
      if( bestIn < 0 || inertia < bestIn - HL_EPS )
      {
         bestIn = inertia;
         memcpy( bestC, C, ( HB_SIZE ) k * d * sizeof( double ) );
         memcpy( bestLab, lab, n * sizeof( int ) );
         bestIt = it > maxIt ? maxIt : it;
      }
   }

   pRet = hb_itemArrayNew( 4 );
   pC = hb_arrayGetItemPtr( pRet, 1 );
   hb_arrayNew( pC, k );
   for( c = 0; c < k; c++ )
   {
      PHB_ITEM pR = hb_arrayGetItemPtr( pC, c + 1 );
      hb_arrayNew( pR, d );
      for( j = 0; j < d; j++ )
         hb_arraySetND( pR, j + 1, bestC[ ( HB_SIZE ) c * d + j ] );
   }
   pL = hb_arrayGetItemPtr( pRet, 2 );
   hb_arrayNew( pL, n );
   for( i = 0; i < n; i++ )
      hb_arraySetNI( pL, i + 1, bestLab[ i ] + 1 );
   hb_arraySetND( pRet, 3, bestIn );
   hb_arraySetNI( pRet, 4, bestIt );
   hb_itemReturnRelease( pRet );

   hb_xfree( C );
   hb_xfree( Cold );
   hb_xfree( bestC );
   hb_xfree( D );
   hb_xfree( lab );
   hb_xfree( bestLab );
   hb_xfree( cnt );
   hb_xfree( mean );
}

/* HL_C_SILHOUETTE( cX, n, d, aGroup (1..G), nG ) --> mean silhouette */
HB_FUNC( HL_C_SILHOUETTE )
{
   const double * X = ( const double * ) hb_parc( 1 );
   int n = hb_parni( 2 ), d = hb_parni( 3 ), G = hb_parni( 5 ), i, j, g;
   double * grp = hl_vector( hb_param( 4, HB_IT_ARRAY ), n ), * sum, tot = 0, a, b, m;
   int * cnt;

   if( n < 1 || G < 1 || ( HB_SIZE ) n * d * sizeof( double ) > hb_parclen( 1 ) )
   {
      hb_xfree( grp );
      hb_retnd( 0 );
      return;
   }
   sum = ( double * ) hl_alloc( G * sizeof( double ) );
   cnt = ( int * ) hl_alloc( G * sizeof( int ) );
   for( i = 0; i < n; i++ )
      cnt[ ( int ) grp[ i ] - 1 ]++;
   for( i = 0; i < n; i++ )
   {
      int gi = ( int ) grp[ i ] - 1;
      if( cnt[ gi ] <= 1 )
         continue;
      memset( sum, 0, G * sizeof( double ) );
      for( j = 0; j < n; j++ )
         if( j != i )
            sum[ ( int ) grp[ j ] - 1 ] += sqrt( hl_dist2( X + ( HB_SIZE ) i * d, X + ( HB_SIZE ) j * d, d ) );
      a = sum[ gi ] / ( cnt[ gi ] - 1 );
      b = -1;
      for( g = 0; g < G; g++ )
         if( g != gi && cnt[ g ] > 0 && ( b < 0 || sum[ g ] / cnt[ g ] < b ) )
            b = sum[ g ] / cnt[ g ];
      m = a > b ? a : b;
      if( b >= 0 && m > 0 )
         tot += ( b - a ) / m;
   }
   hb_retnd( tot / n );
   hb_xfree( grp );
   hb_xfree( sum );
   hb_xfree( cnt );
}

/* ------------------------------------------------------------ logistic */

/* HL_C_LOGGH( cX, n, d, aTarget01, aW ) --> { aGradient, aHessian } of the log loss
   (without the penalty), w[ 1 ] the intercept */
HB_FUNC( HL_C_LOGGH )
{
   const double * X = ( const double * ) hb_parc( 1 );
   int n = hb_parni( 2 ), d = hb_parni( 3 ), D = d + 1, i, j, k;
   double * t = hl_vector( hb_param( 4, HB_IT_ARRAY ), n ), * w = hl_vector( hb_param( 5, HB_IT_ARRAY ), D );
   double * g = ( double * ) hl_alloc( D * sizeof( double ) ), * H = ( double * ) hl_alloc( ( HB_SIZE ) D * D * sizeof( double ) );
   double z, p, r, s;
   PHB_ITEM pRet, pG, pH;

   if( ( HB_SIZE ) n * d * sizeof( double ) > hb_parclen( 1 ) )
      n = 0;
   for( i = 0; i < n; i++ )
   {
      const double * x = X + ( HB_SIZE ) i * d;
      z = w[ 0 ];
      for( j = 0; j < d; j++ )
         z += w[ j + 1 ] * x[ j ];
      if( z >= 0 )
         p = 1 / ( 1 + exp( -( z > 700 ? 700 : z ) ) );
      else
      {
         z = exp( z < -700 ? -700 : z );
         p = z / ( 1 + z );
      }
      r = p - t[ i ];
      s = p * ( 1 - p );
      if( s < HL_EPS * HL_EPS )
         s = HL_EPS * HL_EPS;
      g[ 0 ] += r;
      H[ 0 ] += s;
      for( j = 0; j < d; j++ )
      {
         g[ j + 1 ] += r * x[ j ];
         H[ j + 1 ] += s * x[ j ];
         for( k = j; k < d; k++ )
            H[ ( HB_SIZE ) ( j + 1 ) * D + k + 1 ] += s * x[ j ] * x[ k ];
      }
   }
   pRet = hb_itemArrayNew( 2 );
   pG = hb_arrayGetItemPtr( pRet, 1 );
   hb_arrayNew( pG, D );
   for( j = 0; j < D; j++ )
      hb_arraySetND( pG, j + 1, g[ j ] );
   pH = hb_arrayGetItemPtr( pRet, 2 );
   hb_arrayNew( pH, D );
   for( j = 0; j < D; j++ )
   {
      PHB_ITEM pR = hb_arrayGetItemPtr( pH, j + 1 );
      hb_arrayNew( pR, D );
      for( k = 0; k < D; k++ )
         hb_arraySetND( pR, k + 1, j <= k ? H[ ( HB_SIZE ) j * D + k ] : H[ ( HB_SIZE ) k * D + j ] );
   }
   hb_itemReturnRelease( pRet );
   hb_xfree( t );
   hb_xfree( w );
   hb_xfree( g );
   hb_xfree( H );
}
